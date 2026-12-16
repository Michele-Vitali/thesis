"""
evaluate_model.py - ONLINE evaluation of OpenVLA models in the robosuite simulation (success rate on pick & place).

An OpenVLA server (scripts/evaluations/vla_server.py) is started once and the LoRA adapters are swapped in it, so
many models can be evaluated one after the other. Each model runs N episodes, either from Sobol 6D initial conditions
(object XY, yaw, size XYZ; fixed seed, same generator as the data collection; optional lights+camera domain
randomization) or by replaying the initial conditions of the first N demos of an HDF5 file (--hdf5, overfit check).
An episode succeeds when the object rests on the drop point for 10 consecutive steps (max 400 steps).

Output, inside the model folder (or <adapters_root>/zero_shot_<name>/ for base models):
    evaluation_results_<tag>.json   one row per episode (success, error, steps, grasp debug info)
    success_rate_<tag>.svg          stacked successes/failures bar

Usage (normally launched in parallel by run_online_batch.py):
    python evaluate_model.py --model <adapter_dir> --n_tasks 100 [--domain_rand] [--eval_tag X] [--port 8010]
    python evaluate_model.py --zero_shot --unnorm_key bridge_orig --n_tasks 100
    python evaluate_model.py --n_models 3 --n_tasks 50          # the 3 most recent checkpoints
    python evaluate_model.py --queue queue.json --top_n 3       # queue written by analyze_checkpoints.py
"""

import argparse
import io
import json
import multiprocessing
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
from scripts.expert import custom_env, custom_robot, settings  # noqa: F401 (custom_env/custom_robot are imported for their side effects)
from scripts.expert.action_utils import process_osc_action
from scripts.expert.homing import prepare_episode
from scripts.expert.image_utils import to_dataset_image
from scripts.expert.movements import OSCMovementController
from scripts.metrics.plot_metrics import plot_stacked_success_rate

MAX_STEPS = 400
STABLE_STEPS_TO_SUCCEED = 10

LIGHTING_RANDOMIZATION = {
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
}
CAMERA_RANDOMIZATION = {
    "camera_names": ["frontview"],
    "randomize_position": True,
    "randomize_rotation": True,
    "randomize_fovy": True,
    "position_perturbation_size": 0.03,
    "rotation_perturbation_size": 0.10,
    "fovy_perturbation_size": 3.0,
}


# --------------------------------------------------------------------------- initial conditions
def generate_sobol_conditions(n_samples: int, seed: int) -> list[dict]:
    """6D initial conditions (XY position, yaw, XYZ size) from a scrambled Sobol sequence,
    identical to the one used in main.py for the data collection."""
    sampler = qmc.Sobol(d=6, scramble=True, seed=seed)
    m = max(12, int(np.ceil(np.log2(max(n_samples * 12, 1)))))
    raw_u = sampler.random_base2(m=m)

    table_half_width = settings.table_width / 2.0
    table_top_z = settings.table_height + 0.025  # 0.05 / 2 in TableArena
    robot_xy = np.array([-settings.rob_x, 0.0])

    conditions = []
    for u in raw_u:
        # 1. 3D size (half-sizes)
        half_sizes = settings.object_half_size_min + u[3:6] * (settings.object_half_size_max - settings.object_half_size_min)
        obj_radius = float(np.hypot(half_sizes[0], half_sizes[1]))

        # 2. Planar position (x, y) inside the table bounds, with a margin for the object footprint
        x = -table_half_width + u[0] * (2.0 * table_half_width)
        y = -table_half_width + u[1] * (2.0 * table_half_width)
        if abs(x) + obj_radius > table_half_width or abs(y) + obj_radius > table_half_width:
            continue

        # Radial ring reachable by the robot
        dist_robot = float(np.linalg.norm(np.array([x, y]) - robot_xy))
        if not (settings.radial_range[0] + obj_radius <= dist_robot <= settings.radial_range[1] - obj_radius):
            continue

        # 3. Yaw in [-pi, pi] -> MuJoCo quaternion [w, x, y, z]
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
        raise RuntimeError(f"Generated only {len(conditions)}/{n_samples} valid Sobol conditions.")

    # Shuffle the presentation order without changing the coverage of the 6D space.
    np.random.default_rng(seed).shuffle(conditions)
    return conditions


def get_init_conditions(hdf5_path: Path, demo_name: str) -> dict:
    with h5py.File(hdf5_path, "r") as f:
        attrs = f["data"][demo_name].attrs
        return {
            "init_obj_pos": attrs["object_initial_position_m"],
            "init_obj_quat": np.asarray(attrs["object_initial_quat_wxyz"]),
            "init_obj_size": attrs["object_size_parameters_m"],
        }


def build_tasks(args, n_tasks: int | None) -> list[dict]:
    """One task per episode: {"conditions": ..., "expert_steps": int | None, "name": str | None}."""
    if args.hdf5:
        hdf5_path = Path(args.hdf5).resolve()
        with h5py.File(hdf5_path, "r") as f:
            demos = sorted(f["data"].keys(), key=lambda n: int(n.split("_")[-1]))[: args.max_demos]
            expert_steps = [len(f["data"][d]["obs"]["agentview_rgb"]) for d in demos]
        if demos:
            return [{"conditions": get_init_conditions(hdf5_path, d), "expert_steps": s, "name": d}
                    for d, s in zip(demos, expert_steps)]

    if n_tasks is None:
        n_tasks = int(input("How many tasks you want to evaluate? "))
    conditions = generate_sobol_conditions(n_tasks, settings.base_env_rand_test_seed)
    return [{"conditions": c, "expert_steps": None, "name": None} for c in conditions]


# --------------------------------------------------------------------------- environment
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
            lighting_randomization_args=LIGHTING_RANDOMIZATION,
            randomize_camera=True,
            camera_randomization_args=CAMERA_RANDOMIZATION,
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


def read_observation(env: SingleArmEnv) -> dict:
    try:
        return env._get_observations(force_update=True)
    except TypeError:
        return env._get_observations()


def prepare_rgb(obs: dict, jpeg: bool = True) -> np.ndarray:
    """Camera observation -> 224x224 RGB image, with the same preprocessing as the training data."""
    image = to_dataset_image(obs[settings.dataset_external_camera_observation_key])

    if jpeg:
        buf = io.BytesIO()
        Image.fromarray(image).save(buf, format="JPEG", quality=settings.eval_jpeg_quality)
        image = np.asarray(Image.open(buf).convert("RGB"))

    out_size, area_scale = 224, 0.9
    side = np.sqrt(area_scale)
    off = (1.0 - side) / 2.0
    pil = Image.fromarray(image).resize((out_size, out_size), Image.LANCZOS)
    box = (off * out_size, off * out_size, (off + side) * out_size, (off + side) * out_size)
    pil = pil.resize((out_size, out_size), Image.BILINEAR, box=box)
    return np.ascontiguousarray(np.asarray(pil))


# --------------------------------------------------------------------------- episode
def grasp_yaw_error(eef_quat_xyzw, obj_quat_wxyz, r_top) -> float:
    """Yaw misalignment (degrees, modulo 180) between the gripper and the object."""
    M = R.from_quat(eef_quat_xyzw).as_matrix() @ r_top.T
    psi = np.arctan2(M[1, 0], M[0, 0])
    Mo = R.from_quat(obj_quat_wxyz, scalar_first=True).as_matrix()
    yaw_o = np.arctan2(Mo[1, 0], Mo[0, 0])
    return float(np.degrees((psi - yaw_o + np.pi / 2) % np.pi - np.pi / 2))


def execute_task(env: SingleArmEnv, obs: dict, client: OpenVLAClient, max_steps: int = MAX_STEPS) -> tuple[float, int, bool, dict]:
    """Runs one episode with the model in control. Returns (final XY error, steps, placed, debug info). Closes the env."""
    obj = env.objects[0]
    body_id = env.sim.model.body_name2id(obj.root_body)
    obj_pos0 = np.array(env.sim.data.body_xpos[body_id])
    obj_quat0 = np.array(env.sim.data.body_xquat[body_id])

    table_z = float(env.mujoco_arena.table_top_abs[2])
    rest_z = table_z + obj.size[2]
    target_xy = np.asarray(settings.drop_point, dtype=float)[:2]
    xy_tolerance = settings.phase_tolerances["online"][0]
    r_top = OSCMovementController.R_TOP_GRASP

    total_steps, error = 0, 1.0
    placed = has_lifted = closed = False
    stable_steps = 0
    first_closed_step, yaw_err_at_grasp, max_lift = -1, -1, -1
    arm_action_norms = []

    for step in range(max_steps):
        try:
            image = prepare_rgb(obs, jpeg=False)
            action = process_osc_action(client.predict(image, settings.dataset_task))

            max_lift = max(env.sim.data.body_xpos[body_id][2] - obj_pos0[2], max_lift)
            arm_action_norms.append(np.linalg.norm(action[:6]))

            if action[6] < 0.5 and not closed:
                closed = True
                first_closed_step = step
                yaw_err_at_grasp = grasp_yaw_error(obs["robot0_eef_quat"], obj_quat0, r_top)

            obs, _, _, _ = env.step(action)
            if env.has_renderer:
                env.render()
            total_steps += 1

            obj_xyz = env.sim.data.body_xpos[body_id]
            error = float(np.linalg.norm(obj_xyz[:2] - target_xy))
            z_error = abs(obj_xyz[2] - rest_z)
            if z_error > 0.05:
                has_lifted = True

            if error < xy_tolerance and z_error < 0.002 and has_lifted:
                stable_steps += 1
                if stable_steps >= STABLE_STEPS_TO_SUCCEED:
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

    debug = {
        "grip_closed_step": first_closed_step,
        "max_lift": max_lift,
        "arm_action_norms": arm_action_norms,
        "yaw_err_at_grasp": yaw_err_at_grasp,
    }
    env.close()
    return error, total_steps, placed, debug


def run_episode(task_id: int, task: dict, client: OpenVLAClient, joint_config: dict, osc_config: dict,
                use_domain_rand: bool, render: bool, model_name: str) -> dict:
    if task["name"]:
        print(f"Executing demo: {task['name']}")
    env = create_env(joint_config, task["conditions"], use_domain_rand=use_domain_rand, has_renderer=render)
    prepare_episode(env, joint_config, osc_config)
    observation = read_observation(env)

    t0 = time.monotonic()
    error, total_steps, placed, debug = execute_task(env, observation, client)
    elapsed = time.monotonic() - t0

    success = bool(placed)
    print(f"[Task-{task_id}] {'SUCCESS' if success else 'FAIL'} | Err: {error:.4f} | Steps: {total_steps} | Time: {elapsed:.1f}s")

    res = {"task_id": task_id, "error": error, "success": success, "model_steps": total_steps,
           "model": model_name, "duration": elapsed, **debug}
    if task["expert_steps"] is not None:
        res["expert_steps"] = task["expert_steps"]
        res["step_ratio"] = round(task["expert_steps"] / total_steps, 3) if total_steps > 0 else 0
    return res


# --------------------------------------------------------------------------- server
def wait_for_server(process, server_url: str, timeout: float = 600) -> None:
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
    raise TimeoutError(f"Timeout while starting the OpenVLA server at {server_url}!")


def swap_server_adapter(adapter_path: Path, server_url: str, timeout: float = 300) -> None:
    response = requests.post(f"{server_url}/swap", json={"adapter_path": str(Path(adapter_path).resolve())}, timeout=timeout)
    response.raise_for_status()
    print(f"[SERVER {server_url}] Swapped to adapter: {Path(adapter_path).name}")


def resolve_deploy_config(path: Path, port: int = settings.server_port, zero_shot: bool = False) -> DeployConfig:
    if zero_shot or (path / "config.json").is_file():
        return DeployConfig(openvla_path=path.resolve(), adapter_path=None, port=port)
    if (path / "adapter_config.json").is_file():
        return DeployConfig(openvla_path=settings.openvla_path, adapter_path=path.resolve(), port=port)
    raise FileNotFoundError(f"Neither adapter nor base/merged model were found at: {path}")


# --------------------------------------------------------------------------- models & results
def load_queue(queue_path: Path, categories: list, checkpoints_base_dir: Path, skip_done: bool = True,
               top_n: int | None = None, versions: list | None = None, eval_tag: str | None = None) -> list[Path]:
    """Reads the queue written by analyze_checkpoints.py (grouped by dataset version) and returns the adapter paths to
    evaluate: for every version the best `top_n` ones (already sorted by priority: SICURO -> POTREI -> ...)."""
    queue = json.loads(queue_path.read_text(encoding="utf-8"))
    result_name = f"evaluation_results_{eval_tag}.json" if eval_tag else "evaluation_results.json"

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
                print(f"[Queue] Checkpoint not found on disk, skipping: {entry['run']} step {entry['step']}")
                continue
            if skip_done and (path / result_name).is_file():
                print(f"[Queue] Already evaluated ({result_name}), skipping: {path.name}")
                continue

            models.append(path)
            print(f"[Queue] {ver:<14} {entry['verdict']:<7} {path.name}")

    print(f"[Queue] {len(models)} models to evaluate ({', '.join(categories)})")
    return models


def find_models(args, eval_tag: str) -> list[Path]:
    if args.zero_shot and args.model is None:
        return [Path(settings.openvla_path)]
    if args.queue:
        return load_queue(Path(args.queue), args.categories, args.checkpoint_dir, args.skip_done,
                          args.top_n, args.versions, eval_tag)
    if args.model is None:
        latest = sorted((p for p in args.checkpoint_dir.iterdir() if p.is_dir() and "chkpt" in p.name),
                        key=lambda p: p.stat().st_mtime, reverse=True)
        return latest[: args.n_models]
    return [Path(args.model)]


def save_results(results: list, out_dir: Path, eval_tag: str | None = None) -> None:
    suffix = f"_{eval_tag}" if eval_tag else ""
    (out_dir / f"evaluation_results{suffix}.json").write_text(
        json.dumps(results, indent=4, ensure_ascii=False), encoding="utf-8")


def plot_results(results: list, out_dir: Path, eval_tag: str | None = None) -> None:
    suffix = f"_{eval_tag}" if eval_tag else ""
    successes = sum(1 for x in results if x["success"] is True)
    fails = sum(1 for x in results if x["success"] is False)
    fig = plot_stacked_success_rate(successes, fails)
    fig.savefig(out_dir / f"success_rate{suffix}.svg", dpi=300, bbox_inches="tight")
    plt.close(fig)


def print_final_report(n_successes: int, n_total: int) -> None:
    print("=" * 60)
    print(f"Success rate: {n_successes / max(n_total, 1) * 100: .2f}% ({n_successes}/{n_total})")
    print("=" * 60)


# --------------------------------------------------------------------------- main
def parse_args():
    parser = argparse.ArgumentParser(description="Automated online evaluation of N models.")
    parser.add_argument("--checkpoint_dir", type=Path, default=settings.adapters_root,
                        help="Folder containing the adapters/checkpoints.")
    parser.add_argument("--hdf5", type=str, default=None, help="HDF5 file whose first demos are replayed (overfit check).")
    parser.add_argument("--max_demos", type=int, default=5, help="Number of demos to replay with --hdf5.")
    parser.add_argument("--n_models", type=int, default=1, help="Number of most recent models to evaluate.")
    parser.add_argument("--queue", type=str, default=None,
                        help="JSON written by analyze_checkpoints.py: evaluates the models of the queue (ignores --n_models).")
    # The category names are the verdict values stored in the queue JSON: do not translate them.
    parser.add_argument("--categories", nargs="+", default=["SICURO", "POTREI"],
                        choices=["SICURO", "POTREI", "NON DOVREI", "INCOMPLETO"],
                        help="Queue categories to evaluate (default: SICURO POTREI).")
    parser.add_argument("--skip_done", action=argparse.BooleanOptionalAction, default=True,
                        help="With --queue, skips the models that already have evaluation_results.json (default: yes).")
    parser.add_argument("--model", type=str, default=None, help="Path of the LoRA adapter or of the base openvla-7b folder.")
    parser.add_argument("--zero_shot", action="store_true",
                        help="Evaluates the base OpenVLA without LoRA adapter (uses settings.openvla_path if --model is omitted).")
    parser.add_argument("--unnorm_key", type=str, default=settings.unnorm_key,
                        help="Key of the de-normalization statistics (use 'bridge_orig' for zero-shot OpenVLA).")
    parser.add_argument("--top_n", type=int, default=None,
                        help="With --queue: evaluates only the best N checkpoints PER dataset version (default: all).")
    parser.add_argument("--versions", nargs="+", default=None,
                        help="With --queue: evaluates only these dataset versions (e.g. v4 v3.1).")
    parser.add_argument("--n_tasks", type=int, default=None,
                        help="Episodes per model (asked from the keyboard if omitted).")
    parser.add_argument("--domain_rand", action=argparse.BooleanOptionalAction, default=False,
                        help="Applies the DomainRandomizationWrapper (lights + camera) when --hdf5 is not given (default: no).")
    parser.add_argument("--port", type=int, default=settings.server_port,
                        help="Port of the OpenVLA server (use different ports for parallel instances, e.g. 8000..8003).")
    parser.add_argument("--render", action=argparse.BooleanOptionalAction, default=False,
                        help="Shows the GLFW window (default: False, to allow 4 parallel runs).")
    parser.add_argument("--eval_tag", type=str, default=None,
                        help="Optional suffix of the saved files (e.g. 'base', 'dr', 'zeroshot').")
    return parser.parse_args()


def main():
    args = parse_args()

    # Automatic tag to keep the results of different evaluations separate (an explicit --eval_tag always wins).
    if args.eval_tag:
        eval_tag = args.eval_tag
    elif args.hdf5:
        eval_tag = f"hdf5_{Path(args.hdf5).stem}"
    else:
        eval_tag = "full_dr" if args.domain_rand else "clean"

    joint_config = load_controller_config(default_controller="JOINT_POSITION")
    osc_config = load_controller_config(default_controller="OSC_POSE")
    osc_config.update(settings.osc_config)

    models = find_models(args, eval_tag)
    if not models:
        print("No model to evaluate was found" + (f" in the queue {args.queue}" if args.queue else f" at: {args.checkpoint_dir}"))
        return

    tasks = build_tasks(args, args.n_tasks)
    n_tasks = len(tasks)
    use_hdf5 = tasks[0]["expert_steps"] is not None
    use_domain_rand = args.domain_rand and not use_hdf5
    server_url = f"http://{settings.server_host}:{args.port}"

    print("=" * 60)
    print(f"Starting evaluation on {len(models)} models | Server: {server_url} | unnorm_key: {args.unnorm_key}")
    if use_hdf5:
        print(f"Mode: HDF5 replay ({n_tasks} demos from {Path(args.hdf5).name})")
    else:
        print(f"Mode: Sobol 6D randomization (seed={settings.base_env_rand_test_seed}, domain_rand={args.domain_rand})")
    print("=" * 60)

    server_process, client = None, None
    for model_idx, model_path in enumerate(models):
        print(f"\n>>> Starting evaluation of: {model_path.name} <<<")
        is_last = model_idx == len(models) - 1
        completed = False

        try:
            if server_process is None:
                config = resolve_deploy_config(model_path, port=args.port, zero_shot=args.zero_shot)
                server_process = multiprocessing.get_context("spawn").Process(target=run_server_with_cfg, args=(config,))
                server_process.start()
                wait_for_server(server_process, server_url)
                client = OpenVLAClient(server_url=server_url, unnorm_key=args.unnorm_key, timeout=settings.server_timeout)
            else:
                swap_server_adapter(model_path, server_url)

            results = [
                run_episode(task_id, task, client, joint_config, osc_config, use_domain_rand, args.render, model_path.name)
                for task_id, task in enumerate(tasks)
            ]

            is_base_model = args.zero_shot or (model_path / "config.json").is_file()
            out_dir = Path(args.checkpoint_dir) / f"zero_shot_{model_path.name}" if is_base_model else model_path
            out_dir.mkdir(parents=True, exist_ok=True)
            save_results(results, out_dir, eval_tag=eval_tag)
            print_final_report(sum(r["success"] for r in results), n_tasks)
            plot_results(results, out_dir, eval_tag=eval_tag)
            completed = True

        finally:
            if server_process is not None and (is_last or not completed):
                print("Shutting down the server to free the VRAM...")
                if client is not None:
                    client.close()
                server_process.kill()
                server_process.join()
                time.sleep(3)


if __name__ == "__main__":
    main()