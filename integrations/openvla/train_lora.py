#!/usr/bin/env python3
"""
train_lora.py - Queue of OpenVLA LoRA fine-tuning runs (torchrun, multi-GPU DDP) with a built-in smoke test.

Runs the experiments listed in CONFIGURATIONS one after the other, launching integrations/openvla/finetune.py
with torchrun. Before starting any GPU job it validates the files, the RLDS shards (train + val), the hyperparameters,
the free disk space and the W&B login. Settings shared by all the runs are the TrainExperiment defaults.

Usage:
    python train_lora.py --smoke    # same configurations, 4 steps each, W&B disabled, outputs in /tmp (cleaned up)
    python train_lora.py            # the full queue (run it inside tmux); see CONTINUE_ON_ERROR
Always run the smoke test first: it checks that every configuration trains, validates, saves a best checkpoint
and writes the early-stopping state.
"""

import argparse
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import List

# --------------------------------------------------------------------------- paths
THESIS_ROOT = Path.home() / "Scrivania" / "thesis"
TORCHRUN = THESIS_ROOT / "venv_openvla" / "bin" / "torchrun"
TRAIN_WRAPPER = THESIS_ROOT / "integrations" / "openvla" / "finetune.py"

RLDS_BASE = str(THESIS_ROOT / "rlds_data" / "rlds_base")
RLDS_LIGHT = str(THESIS_ROOT / "rlds_data" / "rlds_lights")
RLDS_CAMERA = str(THESIS_ROOT / "rlds_data" / "rlds_camera")
RLDS_LIGHTS_CAMERA = str(THESIS_ROOT / "rlds_data" / "rlds_light+camera")

RUN_ROOT = THESIS_ROOT / "runs" / "openvla"
ADAPTER_ROOT = THESIS_ROOT / "adapters" / "openvla"
SMOKE_RUN_ROOT = Path("/tmp/openvla_smoke_runs")
SMOKE_ADAPTER_ROOT = Path("/tmp/openvla_smoke_adapters")
HF_HOME = THESIS_ROOT / "cache" / "huggingface"

# Flag that enables the validation in finetune.py (the path is not read, but the file must exist).
VAL_FILE = (
    THESIS_ROOT / "hdf5_data" / "v5.0_no_randomization_better_camera_perturbed_20261113_133035_010799"
    / "splits" / "val.hdf5"
)

# --------------------------------------------------------------------------- fixed settings
MODEL = "openvla/openvla-7b"
DATASET = "prob3_pick_place"
NUM_GPUS = 2
LORA_DROPOUT = "0.05"

# If True, a failed run does not stop the queue (useful for the weekend queue).
CONTINUE_ON_ERROR = True
MIN_FREE_DISK_GB = 20.0
SMOKE_MIN_FREE_DISK_GB = 35.0  # enough room for the full queue

# finetune.py arguments shared by the full runs and the smoke test.
COMMON_ARGS = {
    "--vla_path": MODEL,
    "--dataset_name": DATASET,
    "--val_file": VAL_FILE,
    "--use_lora": "True",
    "--lora_dropout": LORA_DROPOUT,
    "--use_quantization": "False",
    "--image_aug": "True",
    "--save_latest_checkpoint_only": "False",
    "--target_modules": "all-linear",
    "--early_stopping_enabled": "True",
    "--early_stopping_min_rel_delta": "0.005",
    "--early_stopping_ema_alpha": "0.5",
    "--early_stopping_l1_source": "val",
}
FULL_ARGS = {
    "--shuffle_buffer_size": "100000",
    "--val_max_batches": "1000",
    "--early_stopping_target_acc": "0.95",
    "--early_stopping_patience": "5",
}
SMOKE_ARGS = {
    "--shuffle_buffer_size": "256",
    "--val_max_batches": "4",
    "--early_stopping_target_acc": "0.0",
    "--early_stopping_acc_window": "2",
    "--early_stopping_patience": "2",
}
SMOKE_STEPS = {"max_steps": 4, "warmup_steps": 1, "save_steps": 2}


@dataclass(frozen=True)
class TrainExperiment:
    note: str  # run id note, must be unique
    data_dirs: List[str]
    data_weights: List[float]
    # Defaults shared by all the runs; override them per experiment if needed.
    max_steps: int = 60000
    warmup_steps: int = 600
    save_steps: int = 4000
    lr: str = "5e-5"
    batch_size: int = 8
    grad_accum: int = 1
    lora_rank: int = 64
    lora_alpha: int = 32


CONFIGURATIONS: List[TrainExperiment] = [
    # Base + Camera (60/40)
    TrainExperiment(
        note="v9.0_camera_LR5e_5_ACC1_BES16_R64_A32_D005_60k",
        data_dirs=[RLDS_BASE, RLDS_CAMERA],
        data_weights=[0.6, 0.4],
    ),
    # Base + Lights + Camera as separate datasets (50/25/25)
    TrainExperiment(
        note="v9.0_lights_camera_LR5e_5_ACC1_BES16_R64_A32_D005_60k",
        data_dirs=[RLDS_BASE, RLDS_LIGHT, RLDS_CAMERA],
        data_weights=[0.5, 0.25, 0.25],
    ),
    # Base + (Lights + Camera in the same frames) (60/40)
    TrainExperiment(
        note="v9.0_lights+camera_LR5e_5_ACC1_BES16_R64_A32_D005_60k",
        data_dirs=[RLDS_BASE, RLDS_LIGHTS_CAMERA],
        data_weights=[0.6, 0.4],
    ),
]


# --------------------------------------------------------------------------- validation
def has_wandb_login() -> bool:
    netrc = Path.home() / ".netrc"
    return bool(os.environ.get("WANDB_API_KEY")) or (
        netrc.is_file() and "api.wandb.ai" in netrc.read_text(errors="ignore")
    )


def validate(exps: List[TrainExperiment], smoke: bool) -> None:
    """Pre-flight checks on files, hyperparameters, RLDS shards, disk space and W&B login (before using the GPUs)."""
    for path, what in ((TORCHRUN, "torchrun"), (TRAIN_WRAPPER, "finetune.py"), (VAL_FILE, "VAL_FILE")):
        if not path.is_file():
            raise FileNotFoundError(f"{what} not found: {path}")

    seen_notes = set()
    for exp in exps:
        if exp.note in seen_notes:
            raise ValueError(f"Duplicate run_id_note: {exp.note}")
        seen_notes.add(exp.note)
        if exp.max_steps % exp.save_steps != 0:
            raise ValueError(f"[{exp.note}] max_steps ({exp.max_steps}) is not divisible by save_steps ({exp.save_steps})!")
        if exp.warmup_steps >= exp.max_steps:
            raise ValueError(f"[{exp.note}] warmup_steps ({exp.warmup_steps}) >= max_steps ({exp.max_steps})")
        if not exp.data_dirs or len(exp.data_dirs) != len(exp.data_weights):
            raise ValueError(f"[{exp.note}] data_dirs and data_weights do not match")
        if any(w <= 0 for w in exp.data_weights):
            raise ValueError(f"[{exp.note}] All the data_weights must be > 0: {exp.data_weights}")

    shards_info = {}
    for d in dict.fromkeys(d for exp in exps for d in exp.data_dirs):
        ds_path = Path(d) / DATASET
        if not ds_path.is_dir():
            raise FileNotFoundError(
                f"Missing RLDS dataset: {ds_path}. Run prepare_dataset.py and build_dataset.py --publish first!"
            )
        versions = sorted(p for p in ds_path.iterdir() if p.is_dir())
        if not versions:
            raise FileNotFoundError(f"No version folder inside {ds_path}")
        latest = versions[-1]
        n_train = len(list(latest.glob("*train.tfrecord*")))
        n_val = len(list(latest.glob("*val.tfrecord*")))
        if not n_train or not n_val:
            raise FileNotFoundError(f"Missing train/val shards in {latest} (train={n_train}, val={n_val})")
        shards_info[Path(d).name] = f"{latest.name} (train={n_train}, val={n_val})"

    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    ADAPTER_ROOT.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(ADAPTER_ROOT).free / 1024**3
    min_gb = SMOKE_MIN_FREE_DISK_GB if smoke else MIN_FREE_DISK_GB
    if free_gb < min_gb:
        raise RuntimeError(f"Not enough disk space in {ADAPTER_ROOT}: {free_gb:.1f} GB free (at least {min_gb:.0f} GB needed).")

    if not has_wandb_login():
        raise RuntimeError("W&B credentials not found! Run `wandb login` before starting the queue.")

    print(f"[Pre-check OK] {len(exps)} configurations | Free space: {free_gb:.1f} GB | W&B login OK")
    for name, info in shards_info.items():
        print(f"  - {name:<18} -> {info}")


def build_env(smoke: bool) -> dict:
    env = os.environ.copy()
    env.update({
        "TF_CPP_MIN_LOG_LEVEL": "3",
        "TF_ENABLE_ONEDNN_OPTS": "0",
        "OMP_NUM_THREADS": "1",
        "WANDB_MODE": "disabled" if smoke else "online",
        "WANDB_INIT_TIMEOUT": "300",
        "CUDA_VISIBLE_DEVICES": ",".join(str(i) for i in range(NUM_GPUS)),
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": str(HF_HOME),
    })
    # Makes `integrations.openvla.*` importable from any launch directory.
    env["PYTHONPATH"] = ":".join(p for p in (env.get("PYTHONPATH", ""), str(THESIS_ROOT), os.getcwd()) if p)
    return env


def build_command(exp: TrainExperiment, smoke: bool) -> List[str]:
    run_root, adapter_root = (SMOKE_RUN_ROOT, SMOKE_ADAPTER_ROOT) if smoke else (RUN_ROOT, ADAPTER_ROOT)
    args = {
        **COMMON_ARGS,
        **(SMOKE_ARGS if smoke else FULL_ARGS),
        "--data_root_dirs": exp.data_dirs,
        "--dataset_weights": exp.data_weights,
        "--run_root_dir": run_root,
        "--adapter_tmp_dir": adapter_root,
        "--lora_rank": exp.lora_rank,
        "--lora_alpha": exp.lora_alpha,
        "--batch_size": exp.batch_size,
        "--grad_accumulation_steps": exp.grad_accum,
        "--learning_rate": exp.lr,
        "--max_steps": exp.max_steps,
        "--warmup_steps": exp.warmup_steps,
        "--save_steps": exp.save_steps,
        "--run_id_note": exp.note,
    }
    cmd = [str(TORCHRUN), "--standalone", "--nnodes", "1", "--nproc-per-node", str(NUM_GPUS), str(TRAIN_WRAPPER)]
    for key, value in args.items():
        cmd += [key, str(value)]
    return cmd


def check_smoke_artifacts(exp: TrainExperiment) -> None:
    """After a smoke run: the best checkpoint and the early-stopping state must exist and be complete."""
    best_dirs = list(SMOKE_ADAPTER_ROOT.glob(f"*{exp.note}*--best_chkpt"))
    es_states = list(SMOKE_RUN_ROOT.glob(f"*{exp.note}*/early_stopping_state.json"))
    if len(best_dirs) != 1 or len(es_states) != 1:
        raise RuntimeError(f"[{exp.note}] Missing artifacts: best_chkpt={len(best_dirs)}, es_state={len(es_states)}")
    for name in ("dataset_statistics.json", "adapter_config.json"):
        if not (best_dirs[0] / name).is_file():
            raise RuntimeError(f"[{exp.note}] Incomplete checkpoint, {name} missing in {best_dirs[0]}")


def cleanup() -> None:
    for p in (SMOKE_RUN_ROOT, SMOKE_ADAPTER_ROOT):
        shutil.rmtree(p, ignore_errors=True)


# --------------------------------------------------------------------------- main
def run_queue(exps: List[TrainExperiment], smoke: bool) -> None:
    env = build_env(smoke)
    results = []
    t0_total = time.time()

    for idx, exp in enumerate(exps, start=1):
        eff_batch = exp.batch_size * exp.grad_accum * NUM_GPUS
        print("\n" + "=" * 72)
        print(
            f"[{idx}/{len(exps)}] STARTING TRAINING: {exp.note}\n"
            f"  Datasets : {[Path(d).name for d in exp.data_dirs]} | Weights: {exp.data_weights}\n"
            f"  Params   : LR={exp.lr} | Batch/GPU={exp.batch_size} | Accum={exp.grad_accum} (BES={eff_batch})\n"
            f"  LoRA     : Rank={exp.lora_rank} | Alpha={exp.lora_alpha} (scale={exp.lora_alpha / exp.lora_rank:.2f}) | Dropout={LORA_DROPOUT}\n"
            f"  Schedule : Steps={exp.max_steps} | Warmup={exp.warmup_steps} | "
            f"Save every {exp.save_steps} ({exp.max_steps // exp.save_steps} ckpts)"
        )
        print("=" * 72)

        t0 = time.time()
        try:
            subprocess.run(build_command(exp, smoke), env=env, check=True)
            if smoke:
                check_smoke_artifacts(exp)
            print(f"\nTRAINING {exp.note} COMPLETED SUCCESSFULLY in {time.time() - t0:.1f}s!")
            results.append((exp.note, "OK"))
        except subprocess.CalledProcessError as e:
            if smoke:
                raise
            print(f"\nERROR while training configuration {exp.note} (exit code {e.returncode})!")
            results.append((exp.note, f"FAILED (code {e.returncode})"))
            if not CONTINUE_ON_ERROR:
                sys.exit(e.returncode)

    print("\n" + "=" * 72)
    if smoke:
        print(f"ALL {len(exps)} CONFIGURATIONS PASSED THE SMOKE TEST IN {time.time() - t0_total:.1f}s!")
        print("You can launch `python train_lora.py` inside tmux safely.")
    else:
        print("FINAL QUEUE SUMMARY:")
        for note, status in results:
            print(f"  - {note}: {status}")
    print("=" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(description="Runs the OpenVLA LoRA fine-tuning queue (or its smoke test).")
    parser.add_argument("--smoke", action="store_true",
                        help="Smoke test: the same configurations for 4 steps, W&B disabled, outputs in /tmp (cleaned up).")
    smoke = parser.parse_args().smoke

    # The smoke test uses the real configurations, only shortened (no risk of drifting from the real runs).
    exps = [replace(exp, note=f"SMOKE_{i}_{exp.note}", **SMOKE_STEPS)
            for i, exp in enumerate(CONFIGURATIONS, start=1)] if smoke else CONFIGURATIONS

    if not smoke:
        validate(exps, smoke)
        run_queue(exps, smoke)
        return

    cleanup()
    try:
        validate(exps, smoke)
        run_queue(exps, smoke)
    except Exception as exc:
        print(f"\n[SMOKE TEST FAILED]: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        cleanup()


if __name__ == "__main__":
    main()