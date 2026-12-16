#!/usr/bin/env python3
"""
run_online_batch.py - Batch orchestrator for the ONLINE evaluation (evaluate_model.py) of many checkpoints.

Every (model, environment) pair in MODELS_TO_EVALUATE is a job. Jobs are run in parallel by up to 4 worker slots
(2 per GPU, one OpenVLA server port each): a slot starts a job only when its GPU has enough free VRAM
(polled with nvidia-smi), so the GPUs stay busy without running out of memory. Each job runs evaluate_model.py
as a subprocess; a master summary JSON is rewritten after every finished job in evaluations/online_batches/.
Existing result files are never overwritten (a timestamp suffix is added to the tag).

Usage:
    python run_online_batch.py --smoke_test            # 1 job of 1 episode to validate everything, then cleans up
    python run_online_batch.py                         # the full queue (run it inside tmux)
    python run_online_batch.py --max_per_gpu 1 --min_free_gb 24 --skip_existing
"""

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

# ==============================================================================
# 1. PATHS AND HARDWARE CONFIGURATION
# ==============================================================================
THESIS_ROOT = Path.home() / "Scrivania" / "thesis"
PYTHON_BIN = THESIS_ROOT / "venv_openvla" / "bin" / "python"
EVAL_SCRIPT = THESIS_ROOT / "scripts" / "evaluations" / "evaluate_model.py"
ADAPTERS_ROOT = THESIS_ROOT / "adapters" / "openvla"
BATCH_SUMMARY_DIR = THESIS_ROOT / "evaluations" / "online_batches"

# 4 dynamic slots (max 2 evals per 48 GB GPU, ~16-18 GB each): (GPU index, OpenVLA server port).
# Each slot passively waits until its own GPU has >= MIN_FREE_VRAM_PER_EVAL_GB free.
ALL_WORKERS = [("0", 8012), ("0", 8013), ("1", 8010), ("1", 8011)]

MIN_FREE_VRAM_PER_EVAL_GB = 20.0  # ~16 GB really used + ~4 GB margin for the loading/EGL peak
GPU_POLL_INTERVAL_SEC = 30        # nvidia-smi check interval
GPU_STABLE_CHECKS = 2             # consecutive free checks (30 s) required, to avoid false positives between two runs
VRAM_SETTLE_SEC = 45              # wait after a launch before the other slot of the same GPU may read the VRAM

# False = NEVER overwrite existing files: if evaluation_results_<tag>.json exists, a unique timestamp suffix is added.
# True  = skip the job if a complete evaluation_results_<base_tag>.json already exists.
SKIP_EXISTING_COMPLETE = False

# Keep going with the next jobs even if a single job fails.
CONTINUE_ON_ERROR = True


@dataclass(frozen=True)
class OnlineEvalModel:
    """A checkpoint (or the zero-shot model) to evaluate."""
    path: str                         # folder name inside ADAPTERS_ROOT, or absolute path
    n_tasks: int = 100                # Sobol 6D episodes per environment
    tag_prefix: str = ""              # optional prefix in the result file name (e.g. "v9_best")
    envs: tuple[str, ...] = ("clean", "full_dr")
    zero_shot: bool = False
    unnorm_key: Optional[str] = None  # None -> settings.unnorm_key


# ==============================================================================
# 2. MODELS TO EVALUATE
# ==============================================================================
CKPT_NAME = "openvla-7b+prob3_pick_place+b8+lr-5e-05+lora-r64+dropout-0.05--{run}--image_aug--{step}_chkpt"
RUNS = {
    "base": "v9.0_LR5e_5_ACC1_BES16_R64_A16_D005_90k",
    "lights": "v9.0_lights_LR5e_5_ACC1_BES16_R64_A16_D005_90k",
    "camera": "v9.0_camera_LR5e_5_ACC1_BES16_R64_A32_D005_60k",
    "lights_camera": "v9.0_lights_camera_LR5e_5_ACC1_BES16_R64_A32_D005_60k",
    "lights+camera": "v9.0_lights+camera_LR5e_5_ACC1_BES16_R64_A32_D005_60k",
}

# (run key in RUNS, checkpoint step, environment: "clean" or "full_dr")
CHECKPOINTS = [
    ("base", 54000, "clean"),
    ("base", 31500, "full_dr"),
    ("lights", 45000, "full_dr"),
    ("camera", 32000, "clean"),
    ("camera", 40000, "full_dr"),
    ("lights_camera", 24000, "clean"),
    ("lights_camera", 40000, "full_dr"),
    ("lights+camera", 40000, "clean"),
    ("lights+camera", 24000, "full_dr"),
    ("base", 76500, "clean"),
    ("base", 31500, "full_dr"),  # NOTE: identical to the 2nd entry (it will run twice, the 2nd with a timestamp suffix)
    ("lights", 76500, "clean"),
    ("lights", 58500, "full_dr"),
    ("camera", 60000, "clean"),
    ("camera", 48000, "full_dr"),
    ("lights_camera", 56000, "clean"),
    ("lights_camera", 56000, "full_dr"),
    ("lights+camera", 52000, "clean"),
    ("lights+camera", 48000, "full_dr"),
]

MODELS_TO_EVALUATE: list[OnlineEvalModel] = [
    OnlineEvalModel(path=CKPT_NAME.format(run=RUNS[run], step=step), envs=(env,))
    for run, step, env in CHECKPOINTS
]


# ==============================================================================
# 3. PATH RESOLUTION, GPU MONITOR AND UNIQUE TAG
# ==============================================================================
_tag_lock = threading.Lock()
_reserved_tags: set[tuple[Path, str]] = set()
_summary_lock = threading.Lock()


def resolve_model_dir(spec: OnlineEvalModel) -> tuple[Optional[Path], Path]:
    """Returns (model path to pass to the CLI, expected output dir), replicating the logic of evaluate_model.py."""
    if spec.zero_shot and not spec.path:
        return None, ADAPTERS_ROOT / "zero_shot_openvla-7b"

    raw = Path(spec.path)
    model_dir = (raw if raw.is_absolute() else ADAPTERS_ROOT / raw).resolve()
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Model/adapter folder not found: {model_dir}")

    has_adapter = (model_dir / "adapter_config.json").is_file()
    has_base = (model_dir / "config.json").is_file()
    if not has_adapter and not has_base:
        raise FileNotFoundError(f"Neither adapter_config.json nor config.json found inside: {model_dir}")

    is_base = spec.zero_shot or has_base
    return model_dir, (ADAPTERS_ROOT / f"zero_shot_{model_dir.name}") if is_base else model_dir


def get_gpu_free_vram_gb(gpu_index: str) -> Optional[float]:
    """Free VRAM (GB) of the given GPU, read with nvidia-smi (None if unavailable)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            text=True, timeout=10,
        )
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2 and parts[0] == str(gpu_index):
                return float(parts[1]) / 1024.0
    except Exception:
        pass
    return None


def build_unique_eval_tag(out_dir: Path, base_tag: str, expected_tasks: int, skip_existing: bool) -> tuple[str, bool]:
    """
    Returns (eval_tag, should_skip) so that `evaluation_results_<eval_tag>.json` and `success_rate_<eval_tag>.svg`
    NEVER overwrite files already present in `out_dir` (nor tags reserved by another running job).
    """
    def result_json(tag: str) -> Path:
        return out_dir / f"evaluation_results_{tag}.json"

    def candidates():
        yield base_tag
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        yield f"{base_tag}_{ts}"
        n = 2
        while True:
            yield f"{base_tag}_{ts}_{n}"
            n += 1

    with _tag_lock:
        if skip_existing and result_json(base_tag).is_file():
            try:
                existing = json.loads(result_json(base_tag).read_text(encoding="utf-8"))
                if isinstance(existing, list) and len(existing) >= expected_tasks:
                    return base_tag, True
            except Exception:
                pass

        tag = next(c for c in candidates() if not result_json(c).exists() and (out_dir, c) not in _reserved_tags)
        _reserved_tags.add((out_dir, tag))
        return tag, False


# ==============================================================================
# 4. JOB EXECUTION AND VRAM-DRIVEN DYNAMIC WORKERS
# ==============================================================================
def wait_for_gpu_slot(gpu_id: str, port: int, job_queue: queue.Queue, min_free_gb: float) -> bool:
    """
    Passive polling until the GPU has at least `min_free_gb` free for GPU_STABLE_CHECKS consecutive checks.
    Returns False if the queue gets empty in the meantime.
    """
    consecutive_free = 0
    announced_wait = False
    tag = f"[GPU {gpu_id} | :{port}]"

    while not job_queue.empty():
        free_gb = get_gpu_free_vram_gb(gpu_id)
        if free_gb is not None and free_gb >= min_free_gb:
            consecutive_free += 1
            print(f"{tag} Free VRAM: {free_gb:.1f} GB (check {consecutive_free}/{GPU_STABLE_CHECKS} | queue: {job_queue.qsize()})")
            if consecutive_free >= GPU_STABLE_CHECKS:
                return True
        else:
            if consecutive_free > 0:
                print(f"{tag} VRAM dropped to {free_gb} GB (< {min_free_gb:.0f} GB), checks reset.")
            elif not announced_wait:
                free_str = f"{free_gb:.1f} GB" if free_gb is not None else "N/A"
                print(f"{tag} Waiting for free VRAM (current: {free_str}, required: >= {min_free_gb:.0f} GB)...")
                announced_wait = True
            consecutive_free = 0

        for _ in range(GPU_POLL_INTERVAL_SEC):
            if job_queue.empty():
                return False
            time.sleep(1)

    return False


def _summarize_json(model_label: str, env_mode: str, eval_tag: str, json_path: Path, status: str, elapsed: float) -> dict:
    base = {"model": model_label, "env": env_mode, "eval_tag": eval_tag, "json_path": str(json_path)}
    if not json_path.is_file():
        return {**base, "status": "MISSING_JSON", "elapsed_sec": round(elapsed, 1)}

    rows = json.loads(json_path.read_text(encoding="utf-8"))
    n_tot = len(rows)
    n_succ = sum(1 for r in rows if r.get("success") is True)
    denom = max(n_tot, 1)
    return {
        **base,
        "status": status,
        "n_episodes": n_tot,
        "successes": n_succ,
        "success_rate_pct": round(n_succ / denom * 100.0, 2),
        "mean_error": round(sum(float(r.get("error", 0.0)) for r in rows) / denom, 5),
        "mean_steps": round(sum(int(r.get("model_steps", 0)) for r in rows) / denom, 1),
        "elapsed_sec": round(elapsed, 1),
    }


def execute_single_job(
    job_idx: int,
    total_jobs: int,
    spec: OnlineEvalModel,
    env_mode: str,
    gpu_id: str,
    port: int,
    skip_existing: bool,
    smoke_mode: bool = False,
    admission_lock: Optional[threading.Lock] = None,
) -> dict:
    """
    Runs one evaluation. If `admission_lock` is given, this function owns it and releases it exactly once:
    after VRAM_SETTLE_SEC from the launch (so that the other slot of the same GPU reads an up-to-date VRAM),
    or earlier if the job is skipped or fails.
    """
    t0 = time.monotonic()
    holds_lock = admission_lock is not None

    def release_lock() -> None:
        nonlocal holds_lock
        if holds_lock:
            admission_lock.release()
            holds_lock = False

    model_label = Path(spec.path).name if spec.path else "zero_shot_openvla-7b"
    try:
        cli_model_path, out_dir = resolve_model_dir(spec)
        out_dir.mkdir(parents=True, exist_ok=True)

        n_tasks = 1 if smoke_mode else spec.n_tasks
        prefix = "SMOKE_TEST" if smoke_mode else spec.tag_prefix.strip()
        base_tag = "_".join(p for p in (prefix, env_mode, f"n{n_tasks}") if p)
        eval_tag, should_skip = build_unique_eval_tag(out_dir, base_tag, n_tasks, skip_existing and not smoke_mode)
        result_json = out_dir / f"evaluation_results_{eval_tag}.json"
        result_svg = out_dir / f"success_rate_{eval_tag}.svg"

        if should_skip:
            release_lock()
            print(f"[{job_idx}/{total_jobs}] [SKIP] {model_label} | env={env_mode} -> {result_json.name} already present")
            return _summarize_json(model_label, env_mode, eval_tag, result_json, status="SKIPPED", elapsed=0.0)

        cmd = [
            str(PYTHON_BIN), str(EVAL_SCRIPT),
            "--n_tasks", str(n_tasks),
            "--port", str(port),
            "--no-render",
            "--eval_tag", eval_tag,
            "--domain_rand" if env_mode == "full_dr" else "--no-domain_rand",
        ]
        if cli_model_path is not None:
            cmd += ["--model", str(cli_model_path)]
        if spec.zero_shot:
            cmd.append("--zero_shot")
        if spec.unnorm_key:
            cmd += ["--unnorm_key", spec.unnorm_key]

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        env["OMP_NUM_THREADS"] = "2"
        env["PYTHONPATH"] = f"{THESIS_ROOT}:{env.get('PYTHONPATH', '')}".strip(":")

        print(
            f"\n[{job_idx}/{total_jobs}] [GPU {gpu_id} | :{port}] STARTING: {model_label}\n"
            f"    Env: {env_mode} | Episodes: {n_tasks} | File: {result_json.name}"
        )
        proc = subprocess.Popen(cmd, cwd=str(THESIS_ROOT), env=env)

        # Keep the GPU lock until the process has allocated its VRAM (~16 GB).
        if holds_lock:
            deadline = time.monotonic() + VRAM_SETTLE_SEC
            while time.monotonic() < deadline and proc.poll() is None:
                time.sleep(1.0)
            release_lock()

        retcode = proc.wait()
        if retcode != 0:
            raise subprocess.CalledProcessError(retcode, cmd)
        elapsed = time.monotonic() - t0
        if not result_json.is_file():
            raise RuntimeError(f"JSON not generated: {result_json}")

        summary = _summarize_json(model_label, env_mode, eval_tag, result_json, status="OK", elapsed=elapsed)
        print(
            f"[{job_idx}/{total_jobs}] [GPU {gpu_id}] COMPLETED in {elapsed / 60:.1f} min: "
            f"{model_label} ({env_mode}) -> SR = {summary['success_rate_pct']:.1f}% "
            f"({summary['successes']}/{summary['n_episodes']}) | {result_json.name}"
        )
        if smoke_mode:
            result_json.unlink(missing_ok=True)
            result_svg.unlink(missing_ok=True)
        return summary

    except Exception as exc:
        print(f"[{job_idx}/{total_jobs}] [GPU {gpu_id}] ERROR on {model_label} ({env_mode}): {exc}", file=sys.stderr)
        if smoke_mode or not CONTINUE_ON_ERROR:
            raise
        return {"model": model_label, "env": env_mode, "status": f"FAILED: {exc}",
                "elapsed_sec": round(time.monotonic() - t0, 1)}
    finally:
        release_lock()


def dynamic_worker_loop(
    gpu_id: str,
    port: int,
    gpu_lock: threading.Lock,
    job_queue: queue.Queue,
    total_jobs: int,
    summaries: list[dict],
    summary_file: Path,
    skip_existing: bool,
    smoke_mode: bool,
    min_free_gb: float,
) -> None:
    """
    On-demand worker: takes the lock of its GPU, waits until there is enough free VRAM, and only then pulls a job.
    The lock is handed over to execute_single_job, which releases it after VRAM_SETTLE_SEC.
    """
    while not job_queue.empty():
        gpu_lock.acquire()
        lock_handed_over = False
        try:
            if not wait_for_gpu_slot(gpu_id, port, job_queue, min_free_gb):
                return
            try:
                job_idx, spec, env_mode = job_queue.get_nowait()
            except queue.Empty:
                return

            lock_handed_over = True
            try:
                res = execute_single_job(job_idx, total_jobs, spec, env_mode, gpu_id, port,
                                         skip_existing, smoke_mode, admission_lock=gpu_lock)
                with _summary_lock:
                    summaries.append(res)
                    summary_file.write_text(json.dumps(summaries, indent=4, ensure_ascii=False), encoding="utf-8")
            finally:
                job_queue.task_done()
        finally:
            if not lock_handed_over:
                gpu_lock.release()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Dynamic batch orchestrator: fills the slots on GPU 0 and GPU 1 as VRAM becomes free."
    )
    parser.add_argument("--smoke_test", action="store_true",
                        help="Validates all the paths and runs 1 test job of 1 episode as soon as a slot is free, then cleans up.")
    parser.add_argument("--max_per_gpu", type=int, default=2, choices=[1, 2],
                        help="Max parallel workers per GPU (default: 2 -> 4 in total).")
    parser.add_argument("--min_free_gb", type=float, default=MIN_FREE_VRAM_PER_EVAL_GB,
                        help=f"Minimum free VRAM (GB) required to start an eval (default: {MIN_FREE_VRAM_PER_EVAL_GB}).")
    parser.add_argument("--skip_existing", action=argparse.BooleanOptionalAction, default=SKIP_EXISTING_COMPLETE,
                        help="Skip a job if a complete evaluation_results_<base_tag>.json already exists.")
    args = parser.parse_args()

    if not MODELS_TO_EVALUATE:
        print("No model configured in MODELS_TO_EVALUATE. Add the checkpoints in the script and run again.")
        return
    if not PYTHON_BIN.is_file():
        raise FileNotFoundError(f"venv interpreter not found: {PYTHON_BIN}")
    if not EVAL_SCRIPT.is_file():
        raise FileNotFoundError(f"evaluate_model.py not found: {EVAL_SCRIPT}")

    # Validate ALL the models before starting anything.
    all_jobs: list[tuple[OnlineEvalModel, str]] = []
    for spec in MODELS_TO_EVALUATE:
        resolve_model_dir(spec)
        if not spec.envs:
            raise ValueError(f"No environment specified for {spec.path}")
        for env_mode in spec.envs:
            if env_mode not in ("clean", "full_dr"):
                raise ValueError(f"Invalid environment '{env_mode}' (use 'clean' or 'full_dr')")
            all_jobs.append((spec, env_mode))

    # At most `max_per_gpu` workers per GPU.
    counts_per_gpu: dict[str, int] = {}
    active_workers: list[tuple[str, int]] = []
    for gpu_id, port in ALL_WORKERS:
        if counts_per_gpu.get(gpu_id, 0) < args.max_per_gpu:
            active_workers.append((gpu_id, port))
            counts_per_gpu[gpu_id] = counts_per_gpu.get(gpu_id, 0) + 1
    gpu_locks = {gpu_id: threading.Lock() for gpu_id in counts_per_gpu}

    selected_jobs = all_jobs[:1] if args.smoke_test else all_jobs
    job_queue: queue.Queue = queue.Queue()
    for idx, (spec, env_mode) in enumerate(selected_jobs, start=1):
        job_queue.put((idx, spec, env_mode))
    total_jobs = len(selected_jobs)

    BATCH_SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    batch_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_file = BATCH_SUMMARY_DIR / f"{'smoke' if args.smoke_test else 'online'}_batch_{batch_id}.json"

    print("=" * 76)
    print("STARTING " + ("SMOKE TEST (1 episode + cleanup)" if args.smoke_test else f"DYNAMIC BATCH ({total_jobs} jobs)"))
    for gpu_id in sorted(counts_per_gpu):
        free_gb = get_gpu_free_vram_gb(gpu_id)
        ports = [p for g, p in active_workers if g == gpu_id]
        print(f"  GPU {gpu_id} (ports {ports}) -> current free VRAM: {f'{free_gb:.1f} GB' if free_gb is not None else 'N/A'}")
    print(f"  Slot start threshold : >= {args.min_free_gb:.1f} GB free (x{GPU_STABLE_CHECKS} checks)")
    print(f"  Master summary       : {summary_file}")
    print("=" * 76)

    t0_batch = time.monotonic()
    summaries: list[dict] = []
    with ThreadPoolExecutor(max_workers=len(active_workers)) as executor:
        futures = [
            executor.submit(dynamic_worker_loop, gpu_id, port, gpu_locks[gpu_id], job_queue, total_jobs,
                            summaries, summary_file, args.skip_existing, args.smoke_test, args.min_free_gb)
            for gpu_id, port in active_workers
        ]
        for fut in futures:
            fut.result()

    if args.smoke_test:
        summary_file.unlink(missing_ok=True)

    total_min = (time.monotonic() - t0_batch) / 60.0
    print("\n" + "=" * 76)
    if args.smoke_test:
        print(f"SMOKE TEST PASSED IN {total_min:.1f} min! (temporary files cleaned up)")
        print("You can launch the full queue without --smoke_test inside tmux.")
    else:
        print(f"FINAL BATCH SUMMARY (total duration: {total_min:.1f} min)")
        print("-" * 76)
        for s in summaries:
            if "success_rate_pct" in s:
                print(f"  {s['model']:<58} | {s['env']:<7} | "
                      f"SR: {s['success_rate_pct']:5.1f}% ({s['successes']}/{s['n_episodes']}) | {s['eval_tag']}")
            else:
                print(f"  {s['model']:<58} | {s['env']:<7} | {s['status']}")
    print("=" * 76)


if __name__ == "__main__":
    main()