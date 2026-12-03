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
from robosuite import macros
from robosuite.controllers import load_controller_config
from robosuite.environments.manipulation.single_arm_env import SingleArmEnv
from robosuite.wrappers import DomainRandomizationWrapper
from scipy.spatial.transform import Rotation as R
from scipy.stats import qmc

from scripts.evaluations.vla_client import OpenVLAClient
from scripts.evaluations.vla_server import DeployConfig, run_server_with_cfg
from scripts.expert import custom_env, custom_robot, settings
from scripts.expert.action_utils import process_osc_action
from scripts.expert.custom_osc import install_prob3_custom_osc
from scripts.expert.homing import prepare_episode
from scripts.expert.image_utils import to_dataset_image
from scripts.expert.movements import OSCMovementController
from scripts.metrics.plot_metrics import plot_stacked_success_rate


def set_global_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)


def generate_sobol_conditions(n_samples: int, seed: int) -> list[dict]:
    """Genera condizioni iniziali 6D (posizione XY, yaw, dimensioni XYZ) tramite sequenza di Sobol scrambled,
    identica a quella usata in main.py per la raccolta dati."""
    sampler = qmc.Sobol(d=6, scramble=True, seed=seed)
    m = max(12, int(np.ceil(np.log2(max(n_samples * 12, 1)))))
    raw_u = sampler.random_base2(m=m)

    table_half_width = settings.table_width / 2.0
    table_top_z = settings.table_height + 0.025  # 0.05 / 2 in TableArena
    robot_xy = np.array([-settings.rob_x, 0.0])

    conditions = []
    for u in raw_u:
        # 1. Dimensioni 3D (half-sizes)
        half_sizes = settings.object_half_size_min + u[3:6] * (
            settings.object_half_size_max - settings.object_half_size_min
        )
        obj_radius = float(np.hypot(half_sizes[0], half_sizes[1]))

        # 2. Posizione planare (x, y) dentro table_bounds con margine per ingombro oggetto
        x = -table_half_width + u[0] * (2.0 * table_half_width)
        y = -table_half_width + u[1] * (2.0 * table_half_width)

        if abs(x) + obj_radius > table_half_width or abs(y) + obj_radius > table_half_width:
            continue

        xy = np.array([x, y])

        # Vincolo anello radiale raggiungibile dal robot
        dist_robot = float(np.linalg.norm(xy - robot_xy))
        if not (settings.radial_range[0] + obj_radius <= dist_robot <= settings.radial_range[1] - obj_radius):
            continue

        # 3. Orientamento yaw [-pi, pi] -> quaternione MuJoCo [w, x, y, z]
        yaw = -np.pi + u[2] * (2.0 * np.pi)
        quat_wxyz = R.from_euler("z", yaw).as_quat(scalar_first=True)

        conditions.append({
            "init_obj_size": half_sizes.tolist(),
            "init_obj_pos": [float(x), float(y), float(table_top_z + half_sizes[2])],
            "init_obj_quat": quat_wxyz.tolist(),
        })

        if len(conditions) == n_samples:
            break

    if len(conditions) < n_samples:
        raise RuntimeError(f"Generate solo {len(conditions)}/{n_samples} condizioni Sobol valide.")

    # Mescola l'ordine di presentazione senza alterare la copertura dello spazio 6D
    rng = np.random.default_rng(seed)
    rng.shuffle(conditions)
    return conditions


def get_init_conditions(hdf5_path: Path, demo_name) -> dict:
    initial_conditions = {"init_obj_pos": None, "init_obj_quat": None, "init_obj_size": None}
    with h5py.File(hdf5_path, "r") as f:
        demo = f["data"][demo_name]
        initial_conditions["init_obj_pos"] = demo.attrs["object_initial_position_m"]
        initial_conditions["init_obj_quat"] = np.asarray(demo.attrs["object_initial_quat_wxyz"])
        initial_conditions["init_obj_size"] = demo.attrs["object_size_parameters_m"]
    return initial_conditions


def create_env(
    joint_config: dict | None = None,
    init_cond: dict | None = None,
    use_domain_rand: bool = False,
    has_renderer: bool = False,
) -> SingleArmEnv:
    if use_domain_rand:
        macros.USING_INSTANCE_RANDOMIZATION = True

    env = suite.make(
        env_name=settings.env_name,
        init_conditions=init_cond,
        robots=settings.robot,
        gripper_types=settings.gripper_types,
        has_renderer=has_renderer,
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

    if use_domain_rand:
        env = DomainRandomizationWrapper(
            env,
            randomize_color=False,
            randomize_lighting=True,
            lighting_randomization_args={
                "light_names": None,
                "randomize_position": False,
                "randomize_direction": True,
                "randomize_specular": True,
                "randomize_ambient": True,
                "randomize_diffuse": True,
                "randomize_active": False,
                "direction_perturbation_size": 0.4,
                "specular_perturbation_size": 0.15,
                "ambient_perturbation_size": 0.15,
                "diffuse_perturbation_size": 0.25,
            },
            randomize_camera=True,
            camera_randomization_args={
                "camera_names": ["frontview"],
                "randomize_position": True,
                "randomize_rotation": True,
                "randomize_fovy": True,
                "position_perturbation_size": 0.03,
                "rotation_perturbation_size": 0.10,
                "fovy_perturbation_size": 3.0,
            },
            randomize_dynamics=False,
            randomize_on_reset=True,
            randomize_every_n_steps=0,
        )
        env.reset()

    table_z = float(env.mujoco_arena.table_top_abs[2])
    cam_id = env.sim.model.camera_name2id("sideview")
    env.sim.model.cam_pos[cam_id] = [0.0, -0.6, table_z]
    env.sim.model.cam_quat[cam_id] = [0.7071068, 0.7071068, 0.0, 0.0]

    context = getattr(env.sim, "_render_context_offscreen", None)
    if context is not None:
        context.vopt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 0

    env.sim.forward()
    return env


def wait_for_server(process, server_url: str, timeout=600):
    url = f"{server_url}/health"
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        if not process.is_alive():
            raise RuntimeError(f"OpenVLA Server crashed: {process.exitcode}")
        try:
            response = requests.get(url, timeout=2)
            if response.status_code == 200 and response.json().get("status") == "OK":
                print(f"[SERVER {server_url}] Server ready to receive requests!")
                return
        except (requests.RequestException, ValueError, RuntimeError):
            pass
        time.sleep(1)
    raise TimeoutError(f"Timeout avvio server OpenVLA su {server_url}!")


def swap_server_adapter(adapter_path: Path, server_url: str, timeout: float = 300) -> None:
    response = requests.post(
        f"{server_url}/swap",
        json={"adapter_path": str(Path(adapter_path).resolve())},
        timeout=timeout,
    )
    response.raise_for_status()
    print(f"[SERVER {server_url}] Swapped to adapter: {Path(adapter_path).name}")


def resolve_deploy_config(path: Path, port: int = settings.server_port, zero_shot: bool = False) -> DeployConfig:
    if zero_shot or (path / "config.json").is_file():
        return DeployConfig(openvla_path=path.resolve(), adapter_path=None, port=port)

    if (path / "adapter_config.json").is_file():
        return DeployConfig(openvla_path=settings.openvla_path, adapter_path=path.resolve(), port=port)

    raise FileNotFoundError(f"Neither adapter nor base/merged model were found at: {path}")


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
    parser.add_argument("--model", type=str, default=None, help="Path all'adapter LoRA o alla cartella base openvla-7b.")
    parser.add_argument("--zero_shot", action="store_true",
                        help="Valuta il modello base OpenVLA senza adapter LoRA (usa settings.openvla_path se --model è omesso)")
    parser.add_argument("--unnorm_key", type=str, default=settings.unnorm_key,
                        help="Chiave statistiche di denormalizzazione (usa 'bridge_orig' per OpenVLA zero-shot)")
    parser.add_argument("--top_n", type=int, default=None,
                        help="Con --queue: valuta solo i migliori N checkpoint PER VERSIONE dataset (default: tutti)")
    parser.add_argument("--versions", nargs="+", default=None,
                        help="Con --queue: valuta solo queste versioni dataset (es. v4 v3.1)")
    parser.add_argument("--n_tasks", type=int, default=None,
                        help="Numero di episodi per modello (se omesso viene chiesto da tastiera)")
    parser.add_argument("--domain_rand", action=argparse.BooleanOptionalAction, default=False,
                        help="Applica DomainRandomizationWrapper (luci + camera) quando --hdf5 non è passato (default: no)")
    parser.add_argument("--port", type=int, default=settings.server_port,
                        help="Porta del server OpenVLA (usa porte diverse per istanze parallele, es. 8000..8003)")
    parser.add_argument("--render", action=argparse.BooleanOptionalAction, default=False,
                        help="Mostra finestra GLFW (default: False per consentire 4 esecuzioni parallele)")
    parser.add_argument("--eval_tag", type=str, default=None,
                        help="Suffisso opzionale per i file salvati (es. 'base', 'dr', 'zeroshot')")
    args = parser.parse_args()

    # Tag automatico per mantenere separati i risultati delle diverse valutazioni.
    # Un --eval_tag esplicito ha sempre la precedenza.
    if args.eval_tag:
        eval_tag = args.eval_tag
    elif args.hdf5:
        eval_tag = f"hdf5_{Path(args.hdf5).stem}"
    else:
        eval_tag = "full_dr" if args.domain_rand else "clean"

    # install_prob3_custom_osc()
    joint_config = load_controller_config(default_controller="JOINT_POSITION")
    osc_config = load_controller_config(default_controller="OSC_POSE")
    osc_config.update(settings.osc_config)

    models = []
    overfit_demos = []
    hdf5_path = None
    if args.hdf5:
        hdf5_path = Path(args.hdf5).resolve()
        with h5py.File(hdf5_path, "r") as f:
            overfit_demos = sorted(f["data"].keys(), key=lambda n: int(n.split("_")[-1]))[: args.max_demos]
        n_tasks = len(overfit_demos)

    # Find the models
    if args.zero_shot and args.model is None:
        models.append(Path(settings.openvla_path))
    elif args.queue:
        models = load_queue(Path(args.queue), args.categories, settings.adapters_root, args.skip_done,
                            args.top_n, args.versions, eval_tag)
    elif args.model is None:
        models = sorted(
            [p for p in settings.adapters_root.iterdir() if p.is_dir() and "chkpt" in p.name],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )[:args.n_models]
    else:
        models.append(Path(args.model))

    if not models:
        print("No model to evaluate was found" + (f" in the queue {args.queue}" if args.queue else f" at: {settings.adapters_root}"))
        return

    use_hdf5 = bool(args.hdf5 and overfit_demos)
    if not use_hdf5:
        n_tasks = args.n_tasks if args.n_tasks is not None else int(input("How many tasks you want to evaluate? "))
        sobol_conditions = generate_sobol_conditions(n_tasks, target_seed)
    else:
        sobol_conditions = []

    server_url = f"http://{settings.server_host}:{args.port}"

    print("=" * 60)
    print(f"Starting evaluation on {len(models)} models | Server: {server_url} | unnorm_key: {args.unnorm_key}")
    if use_hdf5:
        print(f"Mode: HDF5 replay ({len(overfit_demos)} demos from {hdf5_path.name})")
    else:
        print(f"Mode: Sobol 6D randomization (seed={target_seed}, domain_rand={args.domain_rand})")
    print("=" * 60)

    server_process, client = None, None
    for model_idx, model_path in enumerate(models):
        print(f"\n>>> Starting evaluation of: {model_path.name} <<<")
        is_last = model_idx == len(models) - 1
        completed = False

        try:
            if server_process is None:
                current_config = resolve_deploy_config(model_path, port=args.port, zero_shot=args.zero_shot)
                ctx = multiprocessing.get_context("spawn")
                server_process = ctx.Process(target=run_server_with_cfg, args=(current_config,))
                server_process.start()
                wait_for_server(server_process, server_url)

                client = OpenVLAClient(
                    server_url=server_url,
                    unnorm_key=args.unnorm_key,
                    timeout=settings.server_timeout,
                )
            else:
                swap_server_adapter(model_path, server_url)

            results = []
            n_successes = 0

            for task_id in range(n_tasks):
                current_seed = target_seed + task_id
                set_global_seed(current_seed)

                if use_hdf5:
                    demo_name = overfit_demos[task_id]
                    print(f"Executing demo: {demo_name}")
                    with h5py.File(hdf5_path, "r") as f:
                        expert_steps = len(f["data"][demo_name]["obs"]["agentview_rgb"])
                    initial_conditions = get_init_conditions(hdf5_path, demo_name)
                    env = create_env(joint_config, initial_conditions, use_domain_rand=False, has_renderer=args.render)
                else:
                    initial_conditions = sobol_conditions[task_id]
                    env = create_env(joint_config, initial_conditions, use_domain_rand=args.domain_rand, has_renderer=args.render)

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

                if use_hdf5:
                    res["expert_steps"] = expert_steps
                    res["step_ratio"] = round(expert_steps / total_steps, 3) if total_steps > 0 else 0

                results.append(res)

            is_base_model = args.zero_shot or (model_path / "config.json").is_file()
            out_dir = Path(settings.adapters_root) / f"zero_shot_{model_path.name}" if is_base_model else model_path
            out_dir.mkdir(parents=True, exist_ok=True)
            save_results(results, out_dir, eval_tag=eval_tag)
            print_final_report(n_successes, n_tasks)
            plot_results(results, out_dir, eval_tag=eval_tag)
            completed = True

        finally:
            if server_process is not None and (is_last or not completed):
                print("Chiudo il server per liberare VRAM...")
                if client is not None:
                    client.close()
                server_process.kill()
                server_process.join()
                time.sleep(3)


def load_queue(queue_path: Path, categories: list, checkpoints_base_dir: Path, skip_done: bool = True,
               top_n: int | None = None, versions: list | None = None, eval_tag: str | None = None) -> list:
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
            picked += 1

            path = Path(entry["adapter_path"]) if entry.get("adapter_path") else None
            if (path is None or not path.is_dir()) and entry.get("name"):
                path = checkpoints_base_dir / entry["name"]
            if path is None or not path.is_dir():
                print(f"[Queue] Checkpoint non trovato su disco, salto: {entry['run']} step {entry['step']}")
                continue
            result_name = f"evaluation_results_{eval_tag}.json" if eval_tag else "evaluation_results.json"
            if skip_done and (path / result_name).is_file():
                print(f"[Queue] Già valutato ({result_name}), salto: {path.name}")
                continue

            models.append(path)
            print(f"[Queue] {ver:<14} {entry['verdict']:<7} {path.name}")

    print(f"[Queue] {len(models)} modelli da valutare ({', '.join(categories)})")
    return models


def grasp_alignment(eef_quat_xyzw, obj_quat_wxyz, r_top, grasp_target):
    M = R.from_quat(eef_quat_xyzw).as_matrix() @ r_top.T
    psi = np.arctan2(M[1, 0], M[0, 0])
    tilt = np.degrees(np.arccos(np.clip(M[2, 2], -1, 1)))
    Mo = R.from_quat(obj_quat_wxyz, scalar_first=True).as_matrix()
    yaw_o = np.arctan2(Mo[1, 0], Mo[0, 0])
    yaw_err = np.degrees((psi - yaw_o + np.pi / 2) % np.pi - np.pi / 2)
    return yaw_err, tilt


def execute_task(env: "SingleArmEnv", obs: dict, client: OpenVLAClient, max_steps: int = 400) -> tuple[float, int, bool, dict]:
    total_steps = 0
    error = 1.0
    placed = False
    stable_steps = 0

    obj = env.objects[0]
    body_id = env.sim.model.body_name2id(obj.root_body)
    obj_pos = np.array(env.sim.data.body_xpos[body_id])
    obj_pos0 = obj_pos.copy()
    obj_quat = np.array(env.sim.data.body_xquat[body_id]).copy()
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
            action = process_osc_action(prediction)

            obj_pos1 = np.array(env.sim.data.body_xpos[body_id]).copy()
            current_lift = obj_pos1[2] - obj_pos0[2]
            max_lift = max(current_lift, max_lift)

            arm_action_norms.append(np.linalg.norm(action[:6]))

            if action[6] < 0.5 and not closed:
                closed = True
                first_closed_step = step
                yaw_err_at_grasp, _ = grasp_alignment(obs["robot0_eef_quat"], obj_quat0, r_top, grasp_target)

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

                if z_error > 0.05:
                    has_lifted = True

                if error < settings.phase_tolerances["online"][0] and z_error < 0.002 and has_lifted:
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
        "yaw_err_at_grasp": yaw_err_at_grasp,
    }

    env.close()
    return (error, total_steps, placed, debug_dict)


def read_observation(env: "SingleArmEnv") -> dict:
    try:
        return env._get_observations(force_update=True)
    except TypeError:
        return env._get_observations()


already_saved = False


def prepare_rgb(obs: dict, jpeg: bool = True):
    key = settings.dataset_external_camera_observation_key
    image = to_dataset_image(obs[key])

    if jpeg:
        buf = io.BytesIO()
        Image.fromarray(image).save(buf, format="JPEG", quality=settings.eval_jpeg_quality)
        image = np.asarray(Image.open(buf).convert("RGB"))

    out_size = 224
    area_scale = 0.9
    side = np.sqrt(area_scale)
    off = (1.0 - side) / 2.0
    pil = Image.fromarray(image).resize((out_size, out_size), Image.LANCZOS)
    box = (off * out_size, off * out_size, (off + side) * out_size, (off + side) * out_size)
    pil = pil.resize((out_size, out_size), Image.BILINEAR, box=box)

    return np.ascontiguousarray(np.asarray(pil))


def save_results(results: list, model_path: Path, eval_tag: str | None = None) -> None:
    suffix = f"_{eval_tag}" if eval_tag else ""
    with open(model_path / f"evaluation_results{suffix}.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)


def plot_results(results: list, model_path: Path, eval_tag: str | None = None) -> None:
    suffix = f"_{eval_tag}" if eval_tag else ""
    successes = sum(1 for x in results if x["success"] is True)
    fails = sum(1 for x in results if x["success"] is False)
    fig = plot_stacked_success_rate(successes, fails)
    fig.savefig(model_path / f"success_rate{suffix}.svg", dpi=300, bbox_inches="tight")
    plt.close(fig)


def print_final_report(n_successes, n_total):
    print("=" * 60)
    print(f"Success rate: {n_successes / n_total * 100: .2f}% ({n_successes}/{n_total})")
    print("=" * 60)


if __name__ == "__main__":
    main()