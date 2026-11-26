import argparse
import io
import json
import multiprocessing
import random
import time
import traceback
from pathlib import Path

import h5py
import mujoco
import numpy as np
import requests
import robosuite as suite
from matplotlib import pyplot as plt
from PIL import Image
from robosuite.controllers import load_controller_config
from robosuite.environments.manipulation.single_arm_env import SingleArmEnv

from scripts.evaluations.vla_client import OpenVLAClient
from scripts.evaluations.vla_server import DeployConfig, run_server_with_cfg
from scripts.expert import custom_env, custom_robot, settings
from scripts.expert.action_utils import process_osc_action
from scripts.expert.custom_osc import install_prob3_custom_osc
from scripts.expert.homing import prepare_episode
from scripts.metrics.plot_metrics import plot_stacked_success_rate

import robosuite.utils.transform_utils as T
from scripts.expert.image_utils import to_dataset_image


def set_global_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)

def get_init_conditions(hdf5_path: Path, demo_name) -> dict:
    initial_conditions = {"init_obj_pos": None, "init_obj_quat": None, "init_obj_size": None}
    with h5py.File(hdf5_path, "r") as f:
        demo = f["data"][demo_name]
        initial_conditions["init_obj_pos"] = demo.attrs['object_initial_position_m']
        initial_conditions["init_obj_quat"] = np.asarray(demo.attrs['object_initial_quat_wxyz'])
        initial_conditions["init_obj_size"] = demo.attrs['object_size_parameters_m']
    return initial_conditions

def create_env(joint_config: dict | None = None, init_cond: dict | None = None) -> SingleArmEnv:
    env = suite.make(
        env_name=settings.env_name,
        init_conditions=init_cond,
        robots=settings.robot,
        gripper_types=settings.gripper_types,
        has_renderer=True,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names=settings.dataset_camera_names,
        camera_heights=settings.dataset_image_height,
        camera_widths=settings.dataset_image_width,
        camera_depths=False,
        control_freq=settings.dataset_fps,
        controller_configs=joint_config,
        hard_reset=False,
        horizon=1000,
    )

    table_z = float(env.mujoco_arena.table_top_abs[2])
    cam_id = env.sim.model.camera_name2id("sideview")
    env.sim.model.cam_pos[cam_id] = [0.0, -0.6, table_z]
    env.sim.model.cam_quat[cam_id] = [0.7071068, 0.7071068, 0.0, 0.0]

    context = getattr(env.sim, "_render_context_offscreen", None)
    if context is not None:
        context.vopt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 0

    #env.reset()
    #env.sim.forward()
    return env

def wait_for_server(process, timeout=600):
    url = f"{settings.server_url}/health"
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        if not process.is_alive():
            raise RuntimeError(f"OpenVLA Server crashed: {process.exitcode}")
        try:
            response = requests.get(url, timeout=2)
            if response.status_code == 200 and response.json().get("status") == "OK":
                print("[SERVER] Server ready to receive requests!")
                return
        except (requests.RequestException, ValueError, RuntimeError):
            pass
        time.sleep(1)
    raise TimeoutError("Timeout avvio server OpenVLA!")

def swap_server_adapter(adapter_path: Path, timeout: float = 300) -> None:
    """Ask the running server to merge another LoRA adapter into the already loaded base model."""
    response = requests.post(f"{settings.server_url}/swap",
                             json={"adapter_path": str(Path(adapter_path).resolve())}, timeout=timeout)
    response.raise_for_status()
    print(f"[SERVER] Swapped to adapter: {Path(adapter_path).name}")

def resolve_deploy_config(path: Path) -> DeployConfig:
    if (path / "adapter_config.json").is_file():
        return DeployConfig(openvla_path=settings.openvla_path, adapter_path=path.resolve())

    if (path /"config.json").is_file():
        return DeployConfig(openvla_path=path.resolve(), adapter_path=None)

    raise FileNotFoundError(f"Neither adapter nor merge model were found at: {path}")

def main():
    target_seed = settings.base_env_rand_test_seed
    
    parser = argparse.ArgumentParser(description="Valutazione online automatizzata su N modelli.")
    parser.add_argument("--checkpoint_dir", type=str, default=settings.adapters_root, help="Specifies the checkpoints dir where we have our adapters.")
    parser.add_argument("--hdf5", type=str, default=None, help="Path HDF5 per overfit")
    parser.add_argument("--max_demos", type=int, default=5, help="Numero episodi")
    parser.add_argument("--n_models", type=int, default=1, help="Numero di ultimi modelli da valutare")
    parser.add_argument("--queue", type=str, default=None,
                        help="JSON generato da analyze_checkpoints.py: valuta i modelli della coda (ignora --n_models)")
    parser.add_argument("--categories", nargs="+", default=["SICURO", "POTREI"],
                        choices=["SICURO", "POTREI", "NON DOVREI", "INCOMPLETO"],
                        help="Categorie della coda da valutare (default: SICURO POTREI)")
    parser.add_argument("--skip_done", action=argparse.BooleanOptionalAction, default=True,
                        help="Con --queue, salta i modelli che hanno già evaluation_results.json (default: sì)")
    parser.add_argument("--model", type=str, default=None, help="The path to the singular adapter we want to evaluate.")
    parser.add_argument("--top_n", type=int, default=None,
                        help="Con --queue: valuta solo i migliori N checkpoint PER VERSIONE dataset (default: tutti)")
    parser.add_argument("--versions", nargs="+", default=None,
                        help="Con --queue: valuta solo queste versioni dataset (es. v4 v3.1)")
    parser.add_argument("--n_tasks", type=int, default=None,
                        help="Numero di episodi per modello (se omesso viene chiesto da tastiera)")
    args = parser.parse_args()

    #install_prob3_custom_osc()
    joint_config = load_controller_config(default_controller="JOINT_POSITION")
    osc_config = load_controller_config(default_controller="OSC_POSE")
    osc_config.update(settings.osc_config)

    models = []
    overfit_demos = []
    if args.hdf5:
        hdf5_path = Path(args.hdf5).resolve()
        with h5py.File(hdf5_path, "r") as f:
            overfit_demos = sorted(f["data"].keys(), key=lambda n: int(n.split("_")[-1]))[: args.max_demos]
        n_tasks = len(overfit_demos)

    # Find the models
    # 1. Search for the adapter
    # 2. If not found, fallback to the checkpoint dir!

    if args.queue:
        models = load_queue(Path(args.queue), args.categories, settings.adapters_root, args.skip_done,
                            args.top_n, args.versions)
    elif args.model is None:
        models = sorted(
            [p for p in settings.adapters_root.iterdir() if p.is_dir() and "chkpt" in p.name],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )[:args.n_models]
    else:
        model = Path(args.model)
        models.append(model)

    if not models:
            print("No model to evaluate was found" + (f" in the queue {args.queue}" if args.queue else f" at: {settings.adapters_root}"))
            return

    if not (args.hdf5 and overfit_demos):
        n_tasks = args.n_tasks if args.n_tasks is not None else int(input("How many tasks you want to evaluate? "))

    print("=" * 60)
    print(f"Starting evaluation on {len(models)} models")
    print("=" * 60)

    # Models loop: ONE server process for all the checkpoints. The base model is loaded once and every following
    # checkpoint is hot-swapped through POST /swap (see vla_runtime.SwappableVLA).
    server_process, client = None, None
    for model_idx, model_path in enumerate(models):
        print(f"\n>>> Starting evalaution of: {model_path.name} <<<")
        is_last = model_idx == len(models) - 1
        completed = False

        try:
            if server_process is None:
                current_config = DeployConfig(adapter_path=model_path)
                server_process = multiprocessing.Process(target=run_server_with_cfg, args=(current_config,))
                server_process.start()
                wait_for_server(server_process)

                client = OpenVLAClient(
                    server_url=settings.server_url,
                    unnorm_key=settings.unnorm_key,
                    timeout=settings.server_timeout,
                )
            else:
                swap_server_adapter(model_path)

            results = []
            n_successes = 0

            # Task loop
            for task_id in range(n_tasks):
                current_seed = target_seed + task_id
                set_global_seed(current_seed)
                
                if args.hdf5 and overfit_demos:
                    demo_name = overfit_demos[task_id]
                    print(f"Executing demo: {demo_name}")
                    with h5py.File(hdf5_path, "r") as f:
                        expert_steps = len(f['data'][demo_name]['obs']['agentview_rgb'])
                    initial_conditions = get_init_conditions(hdf5_path, demo_name)
                    env = create_env(joint_config, initial_conditions)
                else:
                    env = create_env(joint_config)

                prepare_episode(env, joint_config, osc_config)
                observation = read_observation(env)

                t0 = time.monotonic()
                error, total_steps, placed, debug_dict = execute_task(env, observation, client)
                elapsed = time.monotonic() - t0


                success = bool(placed)
                if success: 
                    n_successes += 1

                print(f"[Task-{task_id}] {'SUCCESS' if success else 'FAIL'} | Err: {error:.4f} | Steps: {total_steps} | Time: {elapsed:.1f}s")

                res = {
                    "task_id": task_id,
                    "error": error,
                    "success": success,
                    "model_steps": total_steps,
                    "model": model_path.name,
                    "duration": elapsed,
                }

                res.update(debug_dict)

                if args.hdf5 and overfit_demos:
                    res["expert_steps"] = expert_steps
                    res["step_ratio"] = round(expert_steps/total_steps, 3) if total_steps > 0 else 0
                
                results.append(res)

            # Save the results for this model
            save_results(results, model_path)
            print_final_report(n_successes, n_tasks)
            plot_results(results, model_path)
            completed = True

        finally:
            # Kill the server only after the LAST checkpoint, or immediately if something went wrong.
            if server_process is not None and (is_last or not completed):
                print("Chiudo il server per liberare VRAM...")
                if client is not None:
                    client.close()
                server_process.kill()
                server_process.join()
                time.sleep(3)  # Pause for safety

def load_queue(queue_path: Path, categories: list, checkpoints_base_dir: Path, skip_done: bool = True,
               top_n: int | None = None, versions: list | None = None) -> list:
    """Legge la coda di analyze_checkpoints.py (raggruppata per versione dataset) e ritorna i Path degli adapter
    da valutare: per ogni versione i migliori `top_n` (gia' in ordine di priorita' SICURO -> POTREI -> ...)."""
    with open(queue_path, encoding="utf-8") as f:
        queue = json.load(f)

    wanted = set(categories)
    models = []
    for ver, block in queue.items():
        if versions and ver not in versions:
            continue
        picked = 0
        for entry in block["models"]:
            if entry["verdict"] not in wanted:
                continue
            if top_n is not None and picked >= top_n:
                break
            picked += 1          # contato PRIMA di skip_done / controllo su disco: "top N" resta ben definito

            path = Path(entry["adapter_path"]) if entry.get("adapter_path") else None
            if (path is None or not path.is_dir()) and entry.get("name"):
                path = checkpoints_base_dir / entry["name"]      # fallback se la coda arriva da un'altra macchina
            if path is None or not path.is_dir():
                print(f"[Queue] Checkpoint non trovato su disco, salto: {entry['run']} step {entry['step']}")
                continue
            if skip_done and (path / "evaluation_results.json").is_file():
                print(f"[Queue] Già valutato, salto: {path.name}")
                continue

            models.append(path)
            print(f"[Queue] {ver:<14} {entry['verdict']:<7} {path.name}")

    print(f"[Queue] {len(models)} modelli da valutare ({', '.join(categories)})")
    return models

from scipy.spatial.transform import Rotation as R
from scripts.expert.movements import OSCMovementController

def grasp_alignment(eef_quat_xyzw, obj_quat_wxyz, r_top, grasp_target):
    M = R.from_quat(eef_quat_xyzw).as_matrix() @ r_top.T
    psi = np.arctan2(M[1, 0], M[0, 0])
    tilt = np.degrees(np.arccos(np.clip(M[2, 2], -1, 1)))
    Mo = R.from_quat(obj_quat_wxyz, scalar_first=True).as_matrix()
    yaw_o = np.arctan2(Mo[1, 0], Mo[0, 0])
    yaw_err = np.degrees((psi - yaw_o + np.pi / 2) % np.pi - np.pi / 2)
    return yaw_err, tilt

def execute_task(env: "SingleArmEnv", obs: dict, client: OpenVLAClient, max_steps: int = 400) -> tuple[float, int, bool]:
    total_steps = 0
    error = 1.0
    #previous_action = np.zeros(env.action_dim, dtype=float)
    placed = False
    stable_steps = 0

    obj = env.objects[0]
    body_id = env.sim.model.body_name2id(obj.root_body)
    obj_pos = np.array(env.sim.data.body_xpos[body_id])
    obj_pos0 = obj_pos.copy()
    obj_quat = np.array(env.sim.data.body_xquat[body_id]).copy()    # MuJoCo convention!
    obj_quat0 = obj_quat.copy()

    closed = False
    has_lifted = False
    first_closed_step = -1
    yaw_err_at_grasp = -1
    max_lift = -1
    arm_action_norms = []
    r_top = OSCMovementController.R_TOP_GRASP
    grasp_target = obj_pos0 + np.asarray(settings.safe_offset_gripper)

    for step in range(max_steps):
        try:
            image = prepare_rgb(obs, jpeg=False)

            prediction = client.predict(image, settings.dataset_task)

            action = process_osc_action(prediction) # It was (prediction, previous_action)
            #previous_action = action.copy()

            obj_pos1 = np.array(env.sim.data.body_xpos[body_id]).copy()
            current_lift = obj_pos1[2] - obj_pos0[2]
            max_lift = max(current_lift, max_lift)

            arm_action_norms.append(np.linalg.norm(action[:6]))

            if action[6] < 0.5 and not closed:
                closed = True
                first_closed_step = step
                yaw_err_at_grasp, _ = grasp_alignment(obs['robot0_eef_quat'], obj_quat0, r_top, grasp_target)

            next_obs, _, _, _ = env.step(action)
            if env.has_renderer:
                env.render()
            obs = next_obs
            total_steps += 1

            if env.objects:
                obj_xy = env.sim.data.body_xpos[body_id][:2]
                obj_z = env.sim.data.body_xpos[body_id][2]
                target_xy = np.asarray(settings.drop_point, dtype=float)[:2]
                table_z = float(env.mujoco_arena.table_top_abs[2])
                
                error = float(np.linalg.norm(obj_xy - target_xy))
                z_error = abs(obj_z - (table_z + obj.size[2]))

                '''
                dropped = obj_z < table_z - 0.05
                stalled = step > 100 and np.mean(arm_action_norms[-40:]) < 1e-3
                if dropped or stalled:
                    break
                '''
                    
                if z_error > 0.05:
                    has_lifted = True

                if error < settings.phase_tolerances['online'][0] and z_error < 0.002 and has_lifted:
                    stable_steps += 1
                    if stable_steps >= 10:
                        placed = True
                        break
                else:
                    stable_steps = 0

        except requests.RequestException as e:
            print(f"[Task] Network error at step {total_steps}: {e}")
            break
        except Exception:
            print(f"[Task] Unexpected error at step {total_steps}:")
            traceback.print_exc()
            break

    debug_dict = {
        "grip_closed_step": first_closed_step,
        "max_lift": max_lift,
        "arm_action_norms": arm_action_norms,
        "yaw_err_at_grasp": yaw_err_at_grasp
    }
            
    env.close()
    return (error, total_steps, placed, debug_dict)

def read_observation(env: "SingleArmEnv") -> dict:
    try: return env._get_observations(force_update=True)
    except TypeError: return env._get_observations()

already_saved = False

def prepare_rgb(obs: dict, jpeg: bool = True):
    key = settings.dataset_external_camera_observation_key
    image = to_dataset_image(obs[key])

    if jpeg:
        buf = io.BytesIO()
        Image.fromarray(image).save(buf, format="JPEG", quality=settings.eval_jpeg_quality)
        image = np.asarray(Image.open(buf).convert("RGB"))
    
    # Important! Add the center crop!
    out_size = 224
    area_scale = 0.9
    side = np.sqrt(area_scale)
    off = (1.0 - side) / 2.0
    pil = Image.fromarray(image).resize((out_size, out_size), Image.LANCZOS)
    box = (off * out_size, off * out_size, (off + side) * out_size, (off + side) * out_size)
    pil = pil.resize((out_size, out_size), Image.BILINEAR, box=box)
    
    return np.ascontiguousarray(np.asarray(pil))

def save_results(results: list, model_path: Path)-> None:
    with open(model_path / "evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)

def plot_results(results: list, model_path: Path) -> None:
    successes = sum(1 for x in results if x['success'] is True)
    fails = sum(1 for x in results if x['success'] is False)
    fig = plot_stacked_success_rate(successes, fails)
    fig.savefig(model_path / "success_rate.svg", dpi=300, bbox_inches="tight")
    plt.close(fig)

def print_final_report(n_successes, n_total):
    print("=" * 60)
    print(f"Success rate: {n_successes/n_total * 100: .2f}% ({n_successes}/{n_total})")
    print("=" * 60)

if __name__ == "__main__":
    main()