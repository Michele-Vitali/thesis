"""
finetune.py

Simple script for parameter-efficient fine-tuning of OpenVLA models loaded through the HuggingFace AutoClasses, using
HuggingFace PEFT library for low-rank adaptation (LoRA).

Notes & Benchmarks:
    - Requires PEFT (`pip install peft==0.11.1`)
    - LoRA fine-tuning (see parameters below -- no quantization, LoRA rank = 32, target_modules = all-linear):
        + One 48 GB GPU can fit a Batch Size of 12
        + One 80 GB GPU can fit a Batch Size of 24

Run with (use torchrun even with a single GPU, the script relies on the torch.distributed process group):
    - [Single Node Multi-GPU (= $K) ]: torchrun --standalone --nnodes 1 --nproc-per-node $K vla-scripts/finetune.py
    - [Override Config Values]: torchrun --standalone --nnodes 1 --nproc-per-node $K vla-scripts/finetune.py \
                                    --data_root_dir <PATH/TO/RLDS/DATASETS/DIRECTORY> \
                                    --dataset_name <DATASET_NAME> \
                                    --run_root_dir <PATH/TO/LOGS/DIR> \
                                    ...
"""

import inspect
import json
import os
import shutil
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import draccus
import tensorflow as tf
import torch
import torch.distributed as dist
import tqdm
from accelerate import PartialState
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.utils.data import DataLoader, IterableDataset
from transformers import AutoConfig, AutoImageProcessor, AutoModelForVision2Seq, AutoProcessor, BitsAndBytesConfig
from transformers.modeling_outputs import CausalLMOutputWithPast

import wandb
from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor
from prismatic.models.backbones.llm.prompting import PurePromptBuilder, VicunaV15ChatPromptBuilder
from prismatic.util.data_utils import PaddedCollatorForActionPrediction
from prismatic.vla.action_tokenizer import ActionTokenizer
from prismatic.vla.datasets import RLDSBatchTransform, RLDSDataset
from prismatic.vla.datasets.rlds.utils.data_utils import save_dataset_statistics

from transformers import get_cosine_schedule_with_warmup
import dataclasses

import numpy as np
from PIL import Image
import tensorflow_datasets as tfds
from integrations.openvla.data_policy import install_prob3_train_only_statistics

# Disable parallel tokenizers warning.
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "0"

# Define the 8 specific simulation phase names.
PHASE_NAMES = [
    "approach",
    "descend",
    "grasp",
    "lift",
    "transport",
    "align",
    "lower",
    "release",
]


def barrier() -> None:
    """Barrier that is safe also when the process group is not initialized (plain `python finetune.py`)."""
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def install_tfds_files_first_builder() -> None:
    """
    Make `tfds.builder(name, data_dir=...)` prefer the dataset FILES found on disk over any builder CLASS registered
    in this Python process.

    Why: by default TFDS uses the registered class (if one named `name` was imported anywhere) and looks for exactly
    `<data_dir>/<name>/<class VERSION>/`. If that version folder does not exist (e.g. the class says 5.0.0 but the data
    on disk is 6.0.0) TFDS silently builds a builder with EMPTY splits, and `as_dataset()` fails with
    "could not find data in <data_dir>". Reading the files on disk instead always matches what was actually built.
    When no data is found on disk, the original TFDS behaviour is kept (same errors as before).
    """
    from tensorflow_datasets.core import read_only_builder, registered

    if getattr(tfds.builder, "_files_first_patch", False):
        return  # Already installed.

    original_builder = tfds.builder

    def builder_files_first(name, **builder_kwargs):
        if builder_kwargs.get("data_dir") is not None and "version" not in builder_kwargs:
            try:
                return read_only_builder.builder_from_files(name, **builder_kwargs)
            except registered.DatasetNotFoundError:
                pass
        return original_builder(name, **builder_kwargs)

    builder_files_first._files_first_patch = True
    tfds.builder = builder_files_first


def report_tfds_resolution(data_root_dirs, dataset_name) -> None:
    """Print how TFDS resolves each data root (versions on disk, registered class, resulting builder and splits)."""
    from tensorflow_datasets.core import registered

    print("\n" + "=" * 65)
    print(" TFDS DATASET RESOLUTION")
    print("=" * 65)

    registered_version = None
    try:
        cls = registered.imported_builder_cls(dataset_name)
        registered_version = str(cls.VERSION)
        print(f"Registered builder class for `{dataset_name}`: {cls.__module__}.{cls.__name__} "
              f"(VERSION={registered_version})")
        print(f"  defined in: {inspect.getsourcefile(cls)}")
    except registered.DatasetNotFoundError:
        print(f"Registered builder class for `{dataset_name}`: none (TFDS reads the files on disk)")
    except Exception as e:  # Diagnostics must never break training.
        print(f"Registered builder class lookup failed: {e!r}")

    for root in data_root_dirs:
        root = Path(root).expanduser().resolve()
        ds_dir = root / dataset_name
        versions = sorted(p.name for p in ds_dir.iterdir() if p.is_dir()) if ds_dir.is_dir() else []
        print(f"\nRoot            : {root}")
        print(f"Versions on disk: {versions if versions else 'NONE (expected <root>/' + dataset_name + '/<version>/)'}")
        if registered_version is not None and versions and registered_version not in versions:
            print(f"  [WARNING] The registered class says VERSION={registered_version}, but the data on disk is "
                  f"{versions}. Plain TFDS would look for a folder that does not exist (files-first lookup is ON).")
        try:
            b = tfds.builder(dataset_name, data_dir=str(root))
            print(f"Resolved builder: {type(b).__name__} | version={b.version} | data_dir={b.data_dir}")
            print(f"  data folder exists: {b.data_path.exists()} | splits: {list(b.info.splits.keys())}")
        except Exception as e:
            print(f"Resolved builder: FAILED -> {type(e).__name__}: {str(e)[:300]}")
    print("=" * 65 + "\n")


class AccuracyGatedEarlyStopper:
    """
    Two-phase early stopping, updated once per checkpoint.

    Phase 1 (gate closed): training never stops. The gate opens at the first checkpoint where the windowed training
        action accuracy is >= `target_acc`.
    Phase 2 (gate open): the SMOOTHED L1 is monitored. An improvement (EMA < best_EMA * (1 - min_rel_delta)) resets the
        counter, otherwise the counter grows by one. Training stops when the counter reaches `patience`.

    Two separate roles for the L1 (on purpose):
        - RAW L1  -> used to select the best checkpoint (the checkpoint with the lowest raw L1 ever seen). Smoothing
          would blur which checkpoint is actually the best one, so it is never used for selection.
        - EMA L1  -> used only for the stop decision, so that checkpoint-to-checkpoint noise does not reset or
          inflate the patience counter. `ema_alpha=1.0` disables the smoothing.

    Notes:
        - The best raw L1 is tracked from the very first checkpoint (also while the gate is closed). The patience counter
          only runs while the gate is open and starts from zero at the checkpoint where the gate opens.
        - Improvements are measured against the BEST EMA so far (not the previous one), so slow but steady progress
          that is below the threshold at each single checkpoint still accumulates and is eventually counted.
        - Non-finite L1 values (NaN/inf) never count as improvements and do not update the EMA.
    """

    def __init__(self, target_acc: float, patience: int, min_rel_delta: float, ema_alpha: float, state_path: Path):
        if not (0.0 < ema_alpha <= 1.0):
            raise ValueError(f"early_stopping_ema_alpha must be in (0, 1], got {ema_alpha}")
        if min_rel_delta < 0.0:
            raise ValueError(f"early_stopping_min_rel_delta must be >= 0, got {min_rel_delta}")

        self.target_acc = target_acc
        self.patience = patience
        self.min_rel_delta = min_rel_delta
        self.ema_alpha = ema_alpha
        self.state_path = state_path

        self.gate_open = False
        self.gate_step: Optional[int] = None
        self.bad_checkpoints = 0

        # Stop-decision track (smoothed L1).
        self.ema_l1: Optional[float] = None
        self.best_ema = float("inf")
        self.best_ema_step: Optional[int] = None

        # Checkpoint-selection track (raw L1).
        self.best_raw_l1 = float("inf")
        self.best_raw_step: Optional[int] = None
        self.best_raw_ckpt: Optional[str] = None   # Directory the checkpoint was originally saved to.
        self.best_ckpt_copy: Optional[str] = None  # Stable directory holding a copy of the best checkpoint.
        self.new_best_checkpoint = False           # True if the LAST update() found a new best raw L1.

        self.history: list = []

    def update(self, step: int, train_acc: Optional[float], l1: float, ckpt_path: Optional[str] = None) -> bool:
        """Register one checkpoint. Returns True if training should stop."""
        finite = bool(np.isfinite(l1))

        # --- Checkpoint selection on the RAW L1 ---
        self.new_best_checkpoint = finite and l1 < self.best_raw_l1
        if self.new_best_checkpoint:
            self.best_raw_l1, self.best_raw_step, self.best_raw_ckpt = float(l1), step, ckpt_path

        # --- Smoothing + relative-improvement test on the EMA ---
        if finite:
            self.ema_l1 = float(l1) if self.ema_l1 is None else (
                self.ema_alpha * float(l1) + (1.0 - self.ema_alpha) * self.ema_l1
            )
        improved = bool(
            finite and self.ema_l1 is not None and self.ema_l1 < self.best_ema * (1.0 - self.min_rel_delta)
        )
        if improved:
            self.best_ema, self.best_ema_step = self.ema_l1, step

        # --- Gate / patience logic ---
        just_opened = False
        if not self.gate_open:
            if train_acc is not None and train_acc >= self.target_acc:
                self.gate_open, self.gate_step, just_opened = True, step, True
                self.bad_checkpoints = 0
        elif improved:
            self.bad_checkpoints = 0
        else:
            self.bad_checkpoints += 1

        should_stop = self.gate_open and self.bad_checkpoints >= self.patience

        self.history.append(
            {"step": step, "train_acc": train_acc, "l1_raw": float(l1), "l1_ema": self.ema_l1,
             "improved_ema": improved, "new_best_raw": self.new_best_checkpoint,
             "gate_open": self.gate_open, "bad_checkpoints": self.bad_checkpoints}
        )

        acc_str = "n/a" if train_acc is None else f"{train_acc:.4f}"
        ema_str = "n/a" if self.ema_l1 is None else f"{self.ema_l1:.5f}"
        if just_opened:
            print(f"[EarlyStopping] Step {step}: train acc {acc_str} >= {self.target_acc:.2f} -> gate OPEN. "
                  f"Monitoring smoothed L1 (patience={self.patience} checkpoints).")
        elif not self.gate_open:
            print(f"[EarlyStopping] Step {step}: train acc {acc_str} < {self.target_acc:.2f} -> gate closed, keep training.")
        else:
            print(f"[EarlyStopping] Step {step}: L1 raw={l1:.5f} | ema={ema_str} | best_ema={self.best_ema:.5f} "
                  f"(step {self.best_ema_step}) | {'improved' if improved else 'no improvement'} | "
                  f"patience {self.bad_checkpoints}/{self.patience}")
        if self.new_best_checkpoint:
            print(f"[EarlyStopping] Step {step}: NEW BEST checkpoint (raw L1={l1:.5f}).")
        if should_stop:
            print(f"[EarlyStopping] Smoothed L1 did not improve for {self.patience} checkpoints -> STOP. "
                  f"Best checkpoint: step {self.best_raw_step} (raw L1={self.best_raw_l1:.5f}).")
        return should_stop

    def log_dict(self, train_acc: Optional[float]) -> dict:
        return {
            "early_stopping/gate_open": int(self.gate_open),
            "early_stopping/bad_checkpoints": self.bad_checkpoints,
            "early_stopping/l1_ema": self.ema_l1,
            "early_stopping/best_l1_raw": self.best_raw_l1 if np.isfinite(self.best_raw_l1) else None,
            "early_stopping/train_acc_window": train_acc,
        }

    def save(self, stopped: bool) -> None:
        state = {
            "stopped": stopped, "gate_open": self.gate_open, "gate_step": self.gate_step,
            "best_checkpoint_step": self.best_raw_step,
            "best_checkpoint_raw_l1": self.best_raw_l1 if np.isfinite(self.best_raw_l1) else None,
            "best_checkpoint_dir": self.best_ckpt_copy,
            "best_checkpoint_original_dir": self.best_raw_ckpt,
            "best_ema_l1": self.best_ema if np.isfinite(self.best_ema) else None,
            "bad_checkpoints": self.bad_checkpoints,
            "target_acc": self.target_acc, "patience": self.patience,
            "min_rel_delta": self.min_rel_delta, "ema_alpha": self.ema_alpha,
            "history": self.history,
        }
        with open(self.state_path, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)


@dataclass
class FinetuneConfig:
    # Path to OpenVLA model on HuggingFace Hub or local path.
    vla_path: str = "openvla/openvla-7b"

    # Directory paths.
    run_root_dir: Path = Path("runs")
    adapter_tmp_dir: Path = Path("adapter-tmp")

    # Fine-tuning parameters.
    batch_size: int = 16
    max_steps: int = 200_000
    save_steps: int = 5000
    learning_rate: float = 5e-4
    grad_accumulation_steps: int = 1
    image_aug: bool = True
    shuffle_buffer_size: int = 100_000
    save_latest_checkpoint_only: bool = True

    # My modification.
    # Accuracy-gated early stopping (evaluated ONLY at checkpoint steps, i.e. every `save_steps`):
    #   1) never stop before the training action accuracy has reached `early_stopping_target_acc`;
    #   2) once reached, stop if the (smoothed) L1 has not improved for `early_stopping_patience` consecutive checkpoints.
    # The checkpoint with the lowest RAW L1 is kept in `<adapter_tmp_dir>/<exp_id>--best_chkpt`.
    # `max_steps` is still the hard upper bound.
    early_stopping_enabled: bool = True
    early_stopping_target_acc: float = 0.95   # Training action-token accuracy that opens the gate.
    early_stopping_acc_window: int = 500      # Gradient steps averaged to estimate the training accuracy (reduces batch noise).
    early_stopping_patience: int = 5          # N. of CHECKPOINTS without L1 improvement (was: n. of steps).
    early_stopping_min_rel_delta: float = 0.005  # Min. RELATIVE decrease of the smoothed L1 to count as improvement (0.005 = 0.5%).
    early_stopping_ema_alpha: float = 0.5     # EMA weight of the newest checkpoint's L1 (0.5 ~ last 3 ckpts; 1.0 = no smoothing).
    early_stopping_l1_source: str = "val"     # "val" (validation L1 at the checkpoint) or "train" (windowed training L1).
    val_file: Optional[Path] = None     # ON/OFF flag only; path is NOT read. Validation uses RLDS train=False split.
    val_max_batches: int = 1000         # Number of validation batches evaluated at every checkpoint.

    # LoRA arguments.
    use_lora: bool = True
    lora_rank: int = 32
    lora_alpha: Optional[int] = None    # If None -> original OpenVLA recipe: min(lora_rank, 16).
    target_modules: str = "all-linear"  # Original OpenVLA recipe.
    lora_dropout: float = 0.0
    use_quantization: bool = False
    warmup_steps: int = 2000

    # Tracking parameters.
    wandb_project: str = "openvla"
    wandb_entity: str = "michelev-universit-degli-studi-di-bergamo"
    run_id_note: Optional[str] = None

    data_root_dirs: List[str] = dataclasses.field(default_factory=lambda: [
        "thesis/rlds_data/rlds_base",
        #"thesis/rlds_data/rlds_lights"
    ])
    dataset_weights: List[float] = dataclasses.field(default_factory=lambda: [
        1.0,
        #0.4
    ])
    dataset_name: str = "prob3_pick_place"


@draccus.wrap()
def finetune(cfg: FinetuneConfig) -> None:
    print(f"Fine-tuning OpenVLA Model `{cfg.vla_path}` on `{cfg.dataset_name}`")

    # Ensure GPU is available and set distributed process state.
    assert torch.cuda.is_available(), "Fine-tuning assumes at least one GPU is available!"
    distributed_state = PartialState()
    torch.cuda.set_device(device_id := distributed_state.local_process_index)
    torch.cuda.empty_cache()

    # Make TFDS use the dataset files on disk (not a possibly mismatching registered builder class), then report.
    install_tfds_files_first_builder()
    if distributed_state.is_main_process:
        report_tfds_resolution(cfg.data_root_dirs, cfg.dataset_name)

    # Configure unique experiment ID and logging directory.
    exp_id = (
        f"{cfg.vla_path.split('/')[-1]}+{cfg.dataset_name}"
        f"+b{cfg.batch_size * cfg.grad_accumulation_steps}"
        f"+lr-{cfg.learning_rate}"
    )
    if cfg.use_lora:
        exp_id += f"+lora-r{cfg.lora_rank}+dropout-{cfg.lora_dropout}"
    if cfg.use_quantization:
        exp_id += "+q-4bit"
    if cfg.run_id_note is not None:
        exp_id += f"--{cfg.run_id_note}"
    if cfg.image_aug:
        exp_id += "--image_aug"

    # Build run and adapter directories.
    run_dir, adapter_dir = cfg.run_root_dir / exp_id, cfg.adapter_tmp_dir / exp_id
    os.makedirs(run_dir, exist_ok=True)

    # File path for logging fine-grained training metrics.
    fg_log_file = run_dir / "fine_grained_metrics.jsonl"

    # Quantization configuration for 4-bit LoRA training.
    quantization_config = None
    if cfg.use_quantization:
        assert cfg.use_lora, "Quantized training only supported for LoRA fine-tuning!"
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4"
        )

    # Register OpenVLA model to HF Auto Classes.
    AutoConfig.register("openvla", OpenVLAConfig)
    AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
    AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
    AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)

    # Load OpenVLA processor and model using HF AutoClasses.
    processor = AutoProcessor.from_pretrained(cfg.vla_path, trust_remote_code=True)
    vla = AutoModelForVision2Seq.from_pretrained(
        cfg.vla_path,
        torch_dtype=torch.bfloat16,
        quantization_config=quantization_config,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )

    # Move model to target device.
    if cfg.use_quantization:
        vla = prepare_model_for_kbit_training(vla)
    else:
        vla = vla.to(device_id)

    # Wrap model with PEFT LoRA configuration.
    if cfg.use_lora:
        # Original OpenVLA recipe: alpha = min(rank, 16) unless explicitly overridden.
        lora_alpha = cfg.lora_alpha if cfg.lora_alpha is not None else min(cfg.lora_rank, 16)

        lora_config = LoraConfig(
            r=cfg.lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=cfg.target_modules,
            init_lora_weights="gaussian",
        )
        vla = get_peft_model(vla, lora_config)
        vla.print_trainable_parameters()

        if distributed_state.is_main_process:
            print(
                f"[LoRA] rank={cfg.lora_rank} | alpha={lora_alpha} | scaling(alpha/rank)={lora_alpha / cfg.lora_rank} "
                f"| target_modules={cfg.target_modules} | dropout={cfg.lora_dropout}"
            )

        # Keep the trainable LoRA parameters in fp32 (bf16 parameters can swallow small updates at low learning rates).
        # The forward pass still runs in bf16 thanks to torch.autocast.
        first_trainable = next(p for p in vla.parameters() if p.requires_grad)
        if distributed_state.is_main_process:
            print(f"[LoRA] Trainable parameters dtype BEFORE cast: {first_trainable.dtype}")
        for p in vla.parameters():
            if p.requires_grad and p.dtype != torch.float32:
                p.data = p.data.float()
        if distributed_state.is_main_process:
            print(f"[LoRA] Trainable parameters dtype AFTER cast: {next(p for p in vla.parameters() if p.requires_grad).dtype}")

    # Wrap VLA in PyTorch DDP Wrapper only if running distributed
    if distributed_state.use_distributed:
        vla = DDP(vla, device_ids=[device_id], find_unused_parameters=True, gradient_as_bucket_view=True)

    # Helper to access base model whether using DDP or single GPU
    vla_module = vla.module if isinstance(vla, DDP) else vla

    # Initialize AdamW optimizer for trainable parameters.
    trainable_params = [param for param in vla.parameters() if param.requires_grad]
    optimizer = AdamW(trainable_params, lr=cfg.learning_rate)

    # New cosine scheduler for warmup implementation!
    lr_scheduler = get_cosine_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=cfg.warmup_steps,
        num_training_steps=cfg.max_steps
    )

    # Create action tokenizer.
    action_tokenizer = ActionTokenizer(processor.tokenizer)

    # Create batch transformation for RLDS dataset.
    batch_transform = RLDSBatchTransform(
        action_tokenizer,
        processor.tokenizer,
        image_transform=processor.image_processor.apply_transform,
        prompt_builder_fn=PurePromptBuilder if "v01" not in cfg.vla_path else VicunaV15ChatPromptBuilder,
    )

    val_batch_transform = CenterCropBatchTransform(
        action_tokenizer,
        processor.tokenizer,
        image_transform=processor.image_processor.apply_transform,
        prompt_builder_fn=PurePromptBuilder if "v01" not in cfg.vla_path else VicunaV15ChatPromptBuilder
    )

    print_rlds_dataset_report(
        data_root_dirs=cfg.data_root_dirs,
        dataset_name=cfg.dataset_name,
        weights=cfg.dataset_weights,
        split="train",
        image_aug=cfg.image_aug,
        is_main_process=distributed_state.is_main_process,
    )

    if cfg.val_file is not None:
        print_rlds_dataset_report(
            data_root_dirs=cfg.data_root_dirs,
            dataset_name=cfg.dataset_name,
            weights=cfg.dataset_weights,
            split="val",
            image_aug=False,
            is_main_process=distributed_state.is_main_process,
        )

    install_prob3_train_only_statistics(
        data_root_dirs=cfg.data_root_dirs,
        dataset_name=cfg.dataset_name,
        dataset_weights=cfg.dataset_weights
    )

    vla_dataset = MixedRLDSDataset(
        cfg.data_root_dirs,
        cfg.dataset_name,
        cfg.dataset_weights,
        batch_transform,
        resize_resolution=tuple(vla_module.config.image_sizes),
        shuffle_buffer_size=cfg.shuffle_buffer_size,
        image_aug=cfg.image_aug,
    )

    if distributed_state.is_main_process:
        print(f"[Dataset] TRAIN transitions: {vla_dataset.num_transitions()}")

    # Save dataset normalization statistics for inference.
    if distributed_state.is_main_process:
        save_dataset_statistics(vla_dataset.dataset_statistics, run_dir)

    # Create collator and dataloader.
    collator = PaddedCollatorForActionPrediction(
        processor.tokenizer.model_max_length, processor.tokenizer.pad_token_id, padding_side="right"
    )
    dataloader = DataLoader(
        vla_dataset,
        batch_size=cfg.batch_size,
        sampler=None,
        collate_fn=collator,
        num_workers=0,
    )

    # === Validation dataloader ===
    # cfg.val_file is currently only an ON/OFF flag; its path is NOT opened.
    # The actual validation data is loaded from cfg.data_root_dirs with train=False.
    val_dataloader = None
    if cfg.val_file is not None:
        try:
            val_dataset = MixedRLDSDataset(
                cfg.data_root_dirs,
                cfg.dataset_name,
                cfg.dataset_weights,
                val_batch_transform,
                resize_resolution=tuple(vla_module.config.image_sizes),
                shuffle_buffer_size=10000,
                train=False,
                image_aug=False,
                num_shards=distributed_state.num_processes,
                shard_index=distributed_state.process_index,
            )

            if distributed_state.is_main_process:
                for root_dir in cfg.data_root_dirs:
                    audit_rlds_validation_provenance(root_dir, cfg.dataset_name, num_episodes=5)

            val_dataloader = DataLoader(
                val_dataset,
                batch_size=cfg.batch_size,
                sampler=None,
                collate_fn=collator,
                num_workers=0,
            )

            if distributed_state.is_main_process:
                print(
                    f"[Validation] cfg.val_file={cfg.val_file!s} "
                    "(activation flag only; this file is NOT read)"
                )
                for root_dir, source_dataset in zip(cfg.data_root_dirs, val_dataset.datasets):
                    print(
                        f"[Dataset] VALIDATION source={root_dir} | "
                        f"transitions={int(getattr(source_dataset, 'dataset_length', 0))}"
                    )
                print(
                    f"[Dataset] VALIDATION total transitions across all sources: "
                    f"{val_dataset.num_transitions()}"
                )
                print("[Validation] RLDS validation split initialized on all ranks.")
        except Exception as e:
            if distributed_state.is_main_process:
                print(f"[Validation Warning] Impossible to load RLDS validation split: {e}")

    # Synchronize validation initialization across all GPUs.
    init_ok = torch.tensor(
        [1 if val_dataloader is not None else 0],
        device=device_id,
        dtype=torch.int32,
    )

    if distributed_state.use_distributed:
        dist.all_reduce(init_ok, op=dist.ReduceOp.MIN)

    if init_ok.item() == 0:
        raise RuntimeError("Validation dataset initialization failed on at least one GPU. Training aborted.")
    elif distributed_state.is_main_process:
        print("[Validation] Dataset successfully initialized.")

    # Initialize Weights & Biases tracker on main process.
    if distributed_state.is_main_process:
        wandb_name = cfg.run_id_note if cfg.run_id_note else exp_id
        wandb.init(entity=cfg.wandb_entity, project=cfg.wandb_project, name=wandb_name, config=dataclasses.asdict(cfg))

    # Deque objects to store recent training metrics over gradient accumulation steps.
    recent_losses = deque(maxlen=cfg.grad_accumulation_steps)
    recent_action_accuracies = deque(maxlen=cfg.grad_accumulation_steps)
    recent_l1_losses = deque(maxlen=cfg.grad_accumulation_steps)

    # Added fine-grained physical tracking deques for training.
    recent_l1_trans = deque(maxlen=cfg.grad_accumulation_steps)
    recent_l1_rot = deque(maxlen=cfg.grad_accumulation_steps)
    recent_grip_acc = deque(maxlen=cfg.grad_accumulation_steps)

    # Deque objects for action component loss breakdown.
    recent_loss_xyz = deque(maxlen=cfg.grad_accumulation_steps)
    recent_loss_rpy = deque(maxlen=cfg.grad_accumulation_steps)
    recent_loss_gripper = deque(maxlen=cfg.grad_accumulation_steps)

    # Deque objects for individual phase loss breakdown.
    recent_phase_losses = {p: deque(maxlen=cfg.grad_accumulation_steps) for p in PHASE_NAMES}
    recent_loss_open = deque(maxlen=cfg.grad_accumulation_steps)
    recent_loss_close = deque(maxlen=cfg.grad_accumulation_steps)

    # Initialize Early Stopping (decision taken on rank 0, then broadcast to all ranks at checkpoint time).
    if cfg.early_stopping_l1_source not in ("val", "train"):
        raise ValueError(f"early_stopping_l1_source must be 'val' or 'train', got {cfg.early_stopping_l1_source!r}")
    early_stopper = AccuracyGatedEarlyStopper(
        target_acc=cfg.early_stopping_target_acc,
        patience=cfg.early_stopping_patience,
        min_rel_delta=cfg.early_stopping_min_rel_delta,
        ema_alpha=cfg.early_stopping_ema_alpha,
        state_path=run_dir / "early_stopping_state.json",
    )
    # Rolling windows (rank 0 only) used to get a stable estimate of train accuracy / L1 at checkpoint time.
    train_acc_window = deque(maxlen=cfg.early_stopping_acc_window)
    train_l1_window = deque(maxlen=cfg.early_stopping_acc_window)
    stop_training_flag = torch.tensor(0).to(device_id)

    # Start training loop.
    with tqdm.tqdm(total=cfg.max_steps, leave=False) as progress:
        vla.train()
        optimizer.zero_grad()
        for batch_idx, batch in enumerate(dataloader):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                # Forward pass.
                output: CausalLMOutputWithPast = vla(
                    input_ids=batch["input_ids"].to(device_id),
                    attention_mask=batch["attention_mask"].to(device_id),
                    pixel_values=batch["pixel_values"].to(torch.bfloat16).to(device_id),
                    labels=batch["labels"],
                )

                # Standard OpenVLA objective: mean cross-entropy over the action tokens (+ stop token), computed by HF.
                # (The per-group xyz / rpy / gripper losses are still computed below, for logging only.)
                loss = output.loss

            # Normalize loss for gradient accumulation.
            normalized_loss = loss / cfg.grad_accumulation_steps

            # Backward pass.
            normalized_loss.backward()

            # Compute overall action accuracy and L1 loss for logging.
            action_logits = output.logits[:, vla_module.vision_backbone.featurizer.patch_embed.num_patches : -1]
            action_preds = action_logits.argmax(dim=2)
            action_gt = batch["labels"][:, 1:].to(action_preds.device)
            mask = action_gt > action_tokenizer.action_token_begin_idx

            # Compute prediction accuracy.
            correct_preds = (action_preds == action_gt) & mask
            action_accuracy = correct_preds.sum().float() / mask.sum().float()

            # Compute continuous L1 loss on de-tokenized actions.
            continuous_actions_pred = torch.tensor(
                action_tokenizer.decode_token_ids_to_actions(action_preds[mask].cpu().numpy())
            )
            continuous_actions_gt = torch.tensor(
                action_tokenizer.decode_token_ids_to_actions(action_gt[mask].cpu().numpy())
            )
            action_l1_loss = torch.nn.functional.l1_loss(continuous_actions_pred, continuous_actions_gt)

            # Compute fine-grained physical tracking metrics.
            with torch.no_grad():
                num_action_vals = len(continuous_actions_pred) // 7
                if num_action_vals > 0:
                    pred_7d = continuous_actions_pred[:num_action_vals*7].view(-1, 7)
                    gt_7d = continuous_actions_gt[:num_action_vals*7].view(-1, 7)
                    # 1. Translation L1 loss (meters) on X, Y, Z.
                    l1_translation = torch.nn.functional.l1_loss(
                        pred_7d[:, :3], 
                        gt_7d[:, :3]
                    ).item()

                    # 2. Rotation L1 loss (radians) on Roll, Pitch, Yaw.
                    l1_rotation = torch.nn.functional.l1_loss(
                        pred_7d[:, 3:6], 
                        gt_7d[:, 3:6]
                    ).item()

                    # 3. Gripper Accuracy (%).
                    # Predict correctly if both GT and Pred fall on the same side of the 0.5 threshold.
                    gripper_pred_binary = pred_7d[:, 6] > 0.5
                    gripper_gt_binary = gt_7d[:, 6] > 0.5
                    gripper_accuracy = (gripper_pred_binary == gripper_gt_binary).float().mean().item()
                else:
                    l1_translation = 0.0
                    l1_rotation = 0.0
                    gripper_accuracy = 0.0

            # Compute fine-grained losses by action dimension and phase.
            with torch.no_grad():
                num_patches = vla_module.vision_backbone.featurizer.patch_embed.num_patches
                shift_logits = output.logits[:, num_patches:-1, :].contiguous()
                shift_labels = batch["labels"][..., 1:].to(device_id).contiguous()

                loss_per_token = torch.nn.functional.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    reduction="none",
                ).view(shift_labels.size())

                action_token_mask = shift_labels >= action_tokenizer.action_token_begin_idx
                action_token_losses = loss_per_token[action_token_mask]
                action_token_gt = shift_labels[action_token_mask]

                num_action_vectors = len(action_token_losses) // 7
                current_phase_metrics = {}

                if num_action_vectors > 0:
                    losses_7d = action_token_losses[: num_action_vectors * 7].view(-1, 7)
                    gt_7d = action_token_gt[: num_action_vectors * 7].view(-1, 7)

                    l_xyz = losses_7d[:, :3].mean().item()
                    l_rpy = losses_7d[:, 3:6].mean().item()
                    l_grip = losses_7d[:, 6].mean().item()

                    if "phase_id" in batch:
                        phase_ids = batch["phase_id"].to(device_id)
                        for p_idx, p_name in enumerate(PHASE_NAMES):
                            p_mask = phase_ids == p_idx
                            l_p = losses_7d[p_mask].mean().item() if p_mask.any() else 0.0
                            recent_phase_losses[p_name].append(l_p)
                            current_phase_metrics[f"loss_phase_{p_name}"] = sum(recent_phase_losses[p_name]) / len(
                                recent_phase_losses[p_name]
                            )
                    else:
                        gt_actions_continuous = action_tokenizer.decode_token_ids_to_actions(gt_7d.cpu().numpy())
                        gripper_actions = gt_actions_continuous[:, 6]

                        open_mask = torch.tensor(gripper_actions > 0.5, device=device_id)
                        close_mask = ~open_mask

                        l_open = losses_7d[open_mask].mean().item() if open_mask.any() else 0.0
                        l_close = losses_7d[close_mask].mean().item() if close_mask.any() else 0.0

                        recent_loss_open.append(l_open)
                        recent_loss_close.append(l_close)

                        current_phase_metrics["loss_phase_open"] = sum(recent_loss_open) / len(recent_loss_open)
                        current_phase_metrics["loss_phase_close"] = sum(recent_loss_close) / len(recent_loss_close)
                else:
                    l_xyz = l_rpy = l_grip = 0.0
                    for p_name in PHASE_NAMES:
                        current_phase_metrics[f"loss_phase_{p_name}"] = 0.0

            # Store metrics in recent deques.
            recent_losses.append(loss.item())
            recent_action_accuracies.append(action_accuracy.item())
            recent_l1_losses.append(action_l1_loss.item())
            recent_loss_xyz.append(l_xyz)
            recent_loss_rpy.append(l_rpy)
            recent_loss_gripper.append(l_grip)
            
            # Store fine-grained physical tracking metrics.
            recent_l1_trans.append(l1_translation)
            recent_l1_rot.append(l1_rotation)
            recent_grip_acc.append(gripper_accuracy)

            # Compute current gradient step index.
            gradient_step_idx = (batch_idx + 1) // cfg.grad_accumulation_steps

            # Compute smoothened metrics over accumulation steps.
            smoothened_loss = sum(recent_losses) / len(recent_losses)
            smoothened_action_accuracy = sum(recent_action_accuracies) / len(recent_action_accuracies)
            smoothened_l1_loss = sum(recent_l1_losses) / len(recent_l1_losses)

            smoothened_xyz = sum(recent_loss_xyz) / len(recent_loss_xyz)
            smoothened_rpy = sum(recent_loss_rpy) / len(recent_loss_rpy)
            smoothened_gripper = sum(recent_loss_gripper) / len(recent_loss_gripper)

            # Smoothened fine-grained physical tracking metrics.
            smoothened_l1_trans = sum(recent_l1_trans) / len(recent_l1_trans)
            smoothened_l1_rot = sum(recent_l1_rot) / len(recent_l1_rot)
            smoothened_grip_acc = sum(recent_grip_acc) / len(recent_grip_acc)

            grad_norm_value = None

            if (batch_idx + 1) % cfg.grad_accumulation_steps == 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                grad_norm_value = grad_norm.item() if torch.is_tensor(grad_norm) else float(grad_norm)

            # Log metrics to W&B and write to local JSONL log file.
            if distributed_state.is_main_process and (batch_idx + 1) % cfg.grad_accumulation_steps == 0:
                metrics_dict = {
                    "step": gradient_step_idx,
                    "type": "training",
                    "train_loss": smoothened_loss,
                    "action_accuracy": smoothened_action_accuracy,
                    "l1_loss": smoothened_l1_loss,
                    "l1_translation_norm": smoothened_l1_trans,
                    "l1_rotation_norm": smoothened_l1_rot,
                    "gripper_accuracy": smoothened_grip_acc,
                    "loss_xyz": smoothened_xyz,
                    "loss_rpy": smoothened_rpy,
                    "loss_gripper": smoothened_gripper,
                    "grad_norm": grad_norm_value,
                    **current_phase_metrics,
                }

                if gradient_step_idx % 10 == 0:
                    wandb.log(metrics_dict, step=gradient_step_idx)

                with open(fg_log_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps(metrics_dict) + "\n")

            # Optimizer step.
            if (batch_idx + 1) % cfg.grad_accumulation_steps == 0:
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()
                progress.update()

                # Early stopping is NOT decided here: we only collect statistics. The decision is taken at checkpoint time.
                if distributed_state.is_main_process:
                    train_acc_window.append(smoothened_action_accuracy)
                    train_l1_window.append(smoothened_l1_loss)

            # Save model checkpoint at interval steps.
            if (batch_idx + 1) % cfg.grad_accumulation_steps == 0:
                if gradient_step_idx > 0 and gradient_step_idx % cfg.save_steps == 0 or gradient_step_idx == cfg.max_steps:
                    if distributed_state.is_main_process:
                        print(f"Saving Model Checkpoint for Step {gradient_step_idx}")

                        if cfg.use_lora:
                            save_dir = Path(str(adapter_dir) + f"--{gradient_step_idx}_chkpt")
                            os.makedirs(save_dir, exist_ok=True)
                            save_dataset_statistics(vla_dataset.dataset_statistics, save_dir)

                            with open(save_dir / "training_config.json", "w") as f:
                                json.dump(dataclasses.asdict(cfg), f, indent=4, default=str)
                        else:
                            save_dir = run_dir

                        processor.save_pretrained(run_dir)
                        vla_module.save_pretrained(save_dir)

                    # Wait for main process to finish saving.
                    barrier()

                    # Validation on a subset of the validation split (distributed across GPUs).
                    if val_dataloader is not None:
                        total_gpus = distributed_state.num_processes
                        rank = distributed_state.process_index

                        base_batches, remainder = divmod(cfg.val_max_batches, total_gpus)
                        batches_per_gpu = base_batches + (1 if rank < remainder else 0)

                        if distributed_state.is_main_process:
                            print(
                                f"[Validation] Validation at step {gradient_step_idx} on "
                                f"up to {cfg.val_max_batches} batches "
                                f"(rank 0: {base_batches + (1 if remainder > 0 else 0)}; "
                                f"{total_gpus} GPU(s))..."
                            )

                        vla_module.eval()

                        # Accumulate metric numerators and denominators, not per-batch means.
                        # This makes the final result independent of batch sizes and shard sizes.
                        val_loss_sum = 0.0
                        val_supervised_tokens = 0

                        val_correct_tokens = 0
                        val_action_tokens = 0

                        val_l1_sum = 0.0
                        val_action_values = 0

                        val_trans_l1_sum = 0.0
                        val_trans_values = 0
                        val_rot_l1_sum = 0.0
                        val_rot_values = 0

                        val_grip_correct = 0
                        val_grip_values = 0

                        val_xyz_loss_sum = 0.0
                        val_xyz_loss_values = 0
                        val_rpy_loss_sum = 0.0
                        val_rpy_loss_values = 0
                        val_grip_loss_sum = 0.0
                        val_grip_loss_values = 0

                        val_batches_processed = 0

                        with torch.no_grad():
                            for val_batch_idx, val_batch in enumerate(val_dataloader):
                                if val_batch_idx >= batches_per_gpu:
                                    break

                                labels = val_batch["labels"].to(device_id)

                                with torch.autocast("cuda", dtype=torch.bfloat16):
                                    val_output = vla_module(
                                        input_ids=val_batch["input_ids"].to(device_id),
                                        attention_mask=val_batch["attention_mask"].to(device_id),
                                        pixel_values=val_batch["pixel_values"].to(torch.bfloat16).to(device_id),
                                        labels=labels,
                                    )

                                val_batches_processed += 1

                                num_patches = vla_module.vision_backbone.featurizer.patch_embed.num_patches
                                shift_logits = val_output.logits[:, num_patches:-1, :].contiguous()
                                shift_labels = labels[:, 1:].contiguous()

                                # Token-level CE. Ignore prompt/padding positions (-100).
                                loss_per_token = torch.nn.functional.cross_entropy(
                                    shift_logits.float().view(-1, shift_logits.size(-1)),
                                    shift_labels.view(-1),
                                    reduction="none",
                                    ignore_index=-100,
                                ).view(shift_labels.size())

                                supervised_mask = shift_labels != -100
                                val_loss_sum += loss_per_token[supervised_mask].double().sum().item()
                                val_supervised_tokens += supervised_mask.sum().item()

                                # Action tokens only. Use >= so the first valid action-token ID is included.
                                action_token_mask = shift_labels >= action_tokenizer.action_token_begin_idx
                                val_preds = shift_logits.argmax(dim=-1)
                                val_correct_tokens += (
                                    (val_preds == shift_labels) & action_token_mask
                                ).sum().item()
                                val_action_tokens += action_token_mask.sum().item()

                                # Decode per sample so that 7D action vectors are never accidentally
                                # concatenated across samples with different valid sequence lengths.
                                for sample_idx in range(shift_labels.shape[0]):
                                    sample_mask = action_token_mask[sample_idx]
                                    if not sample_mask.any():
                                        continue

                                    pred_ids = val_preds[sample_idx][sample_mask].detach().cpu().numpy()
                                    gt_ids = shift_labels[sample_idx][sample_mask].detach().cpu().numpy()

                                    pred_actions = torch.as_tensor(
                                        action_tokenizer.decode_token_ids_to_actions(pred_ids),
                                        dtype=torch.float32,
                                    ).reshape(-1)
                                    gt_actions = torch.as_tensor(
                                        action_tokenizer.decode_token_ids_to_actions(gt_ids),
                                        dtype=torch.float32,
                                    ).reshape(-1)

                                    common_values = min(pred_actions.numel(), gt_actions.numel())
                                    if common_values == 0:
                                        continue

                                    pred_actions = pred_actions[:common_values]
                                    gt_actions = gt_actions[:common_values]

                                    abs_errors = torch.abs(pred_actions - gt_actions)
                                    val_l1_sum += abs_errors.double().sum().item()
                                    val_action_values += common_values

                                    # Physical metrics require complete 7D action vectors.
                                    num_action_vectors = common_values // 7
                                    if num_action_vectors == 0:
                                        continue

                                    usable_values = num_action_vectors * 7
                                    pred_7d = pred_actions[:usable_values].view(-1, 7)
                                    gt_7d = gt_actions[:usable_values].view(-1, 7)

                                    trans_errors = torch.abs(pred_7d[:, :3] - gt_7d[:, :3])
                                    rot_errors = torch.abs(pred_7d[:, 3:6] - gt_7d[:, 3:6])

                                    val_trans_l1_sum += trans_errors.double().sum().item()
                                    val_trans_values += trans_errors.numel()
                                    val_rot_l1_sum += rot_errors.double().sum().item()
                                    val_rot_values += rot_errors.numel()

                                    grip_pred_binary = pred_7d[:, 6] > 0.5
                                    grip_gt_binary = gt_7d[:, 6] > 0.5
                                    val_grip_correct += (
                                        grip_pred_binary == grip_gt_binary
                                    ).sum().item()
                                    val_grip_values += grip_gt_binary.numel()

                                # Per-dimension CE losses. Preserve sample boundaries before grouping
                                # the action tokens into [x, y, z, roll, pitch, yaw, gripper].
                                for sample_idx in range(shift_labels.shape[0]):
                                    sample_losses = loss_per_token[sample_idx][
                                        action_token_mask[sample_idx]
                                    ]
                                    num_action_vectors = sample_losses.numel() // 7
                                    if num_action_vectors == 0:
                                        continue

                                    losses_7d = sample_losses[:num_action_vectors * 7].view(-1, 7)

                                    xyz_losses = losses_7d[:, :3]
                                    rpy_losses = losses_7d[:, 3:6]
                                    grip_losses = losses_7d[:, 6]

                                    val_xyz_loss_sum += xyz_losses.double().sum().item()
                                    val_xyz_loss_values += xyz_losses.numel()
                                    val_rpy_loss_sum += rpy_losses.double().sum().item()
                                    val_rpy_loss_values += rpy_losses.numel()
                                    val_grip_loss_sum += grip_losses.double().sum().item()
                                    val_grip_loss_values += grip_losses.numel()

                        # Reduce global sums and counts across all ranks.
                        val_stats = torch.tensor(
                            [
                                val_loss_sum,
                                val_supervised_tokens,
                                val_correct_tokens,
                                val_action_tokens,
                                val_l1_sum,
                                val_action_values,
                                val_trans_l1_sum,
                                val_trans_values,
                                val_rot_l1_sum,
                                val_rot_values,
                                val_grip_correct,
                                val_grip_values,
                                val_xyz_loss_sum,
                                val_xyz_loss_values,
                                val_rpy_loss_sum,
                                val_rpy_loss_values,
                                val_grip_loss_sum,
                                val_grip_loss_values,
                                val_batches_processed,
                            ],
                            device=device_id,
                            dtype=torch.float64,
                        )

                        if distributed_state.use_distributed:
                            dist.all_reduce(val_stats, op=dist.ReduceOp.SUM)

                        if distributed_state.is_main_process:
                            (
                                total_loss_sum,
                                total_supervised_tokens,
                                total_correct_tokens,
                                total_action_tokens,
                                total_l1_sum,
                                total_action_values,
                                total_trans_l1_sum,
                                total_trans_values,
                                total_rot_l1_sum,
                                total_rot_values,
                                total_grip_correct,
                                total_grip_values,
                                total_xyz_loss_sum,
                                total_xyz_loss_values,
                                total_rpy_loss_sum,
                                total_rpy_loss_values,
                                total_grip_loss_sum,
                                total_grip_loss_values,
                                total_val_batches,
                            ) = val_stats.tolist()

                            def safe_div(numerator, denominator):
                                return numerator / denominator if denominator > 0 else 0.0

                            avg_val_loss = safe_div(total_loss_sum, total_supervised_tokens)
                            avg_val_acc = safe_div(total_correct_tokens, total_action_tokens)
                            avg_val_l1 = safe_div(total_l1_sum, total_action_values)
                            avg_val_l1_trans = safe_div(total_trans_l1_sum, total_trans_values)
                            avg_val_l1_rot = safe_div(total_rot_l1_sum, total_rot_values)
                            avg_val_grip_acc = safe_div(total_grip_correct, total_grip_values)

                            avg_val_xyz = safe_div(total_xyz_loss_sum, total_xyz_loss_values)
                            avg_val_rpy = safe_div(total_rpy_loss_sum, total_rpy_loss_values)
                            avg_val_gripper = safe_div(total_grip_loss_sum, total_grip_loss_values)
                            avg_val_custom = avg_val_xyz + avg_val_rpy + avg_val_gripper

                            if total_val_batches > 0:
                                wandb.log({
                                    "val/loss": avg_val_loss,
                                    "val/loss_custom": avg_val_custom,
                                    "val/action_accuracy": avg_val_acc,
                                    "val/l1_loss": avg_val_l1,
                                    "val/l1_translation_norm": avg_val_l1_trans,
                                    "val/l1_rotation_norm": avg_val_l1_rot,
                                    "val/gripper_accuracy": avg_val_grip_acc,
                                    "val/loss_xyz": avg_val_xyz,
                                    "val/loss_rpy": avg_val_rpy,
                                    "val/loss_gripper": avg_val_gripper,
                                    "val/batches": int(total_val_batches),
                                }, step=gradient_step_idx)

                                val_metrics_dict = {
                                    "step": gradient_step_idx,
                                    "type": "validation",
                                    "val/loss": avg_val_loss,
                                    "val/loss_custom": avg_val_custom,
                                    "val/action_accuracy": avg_val_acc,
                                    "val/l1_loss": avg_val_l1,
                                    "val/l1_translation_norm": avg_val_l1_trans,
                                    "val/l1_rotation_norm": avg_val_l1_rot,
                                    "val/gripper_accuracy": avg_val_grip_acc,
                                    "val/loss_xyz": avg_val_xyz,
                                    "val/loss_rpy": avg_val_rpy,
                                    "val/loss_gripper": avg_val_gripper,
                                    "val/batches": int(total_val_batches),
                                }

                                with open(fg_log_file, "a", encoding="utf-8") as f:
                                    f.write(json.dumps(val_metrics_dict) + "\n")

                                print(
                                    f"[Validation Success] Batches: {int(total_val_batches)} | "
                                    f"Custom: {avg_val_custom:.4f} | "
                                    f"Trans_norm: {avg_val_l1_trans:.5f} | "
                                    f"Rot_norm: {avg_val_l1_rot:.5f} | "
                                    f"Grip_Acc: {avg_val_grip_acc:.4f} | "
                                    f"L1_Tot: {avg_val_l1:.5f}"
                                )
                            else:
                                print("[Validation Warning] No validation batches were processed.")

                            # --- Early stopping decision (rank 0) ---
                            if cfg.early_stopping_enabled:
                                es_train_acc = (
                                    sum(train_acc_window) / len(train_acc_window) if len(train_acc_window) > 0 else None
                                )
                                if cfg.early_stopping_l1_source == "val":
                                    es_l1 = avg_val_l1 if total_val_batches > 0 else None
                                else:
                                    es_l1 = sum(train_l1_window) / len(train_l1_window) if len(train_l1_window) > 0 else None

                                if es_l1 is None:
                                    print("[EarlyStopping] No L1 available at this checkpoint: skipping the update.")
                                else:
                                    es_ckpt = str(save_dir)
                                    should_stop = early_stopper.update(gradient_step_idx, es_train_acc, es_l1, es_ckpt)
                                    if should_stop:
                                        stop_training_flag.fill_(1)

                                    # Keep a stable copy of the checkpoint with the lowest raw L1 (always up to date,
                                    # also if the run crashes or reaches max_steps without early stopping).
                                    if early_stopper.new_best_checkpoint:
                                        best_ckpt_dir = Path(str(adapter_dir) + "--best_chkpt")
                                        if best_ckpt_dir.exists():
                                            shutil.rmtree(best_ckpt_dir)
                                        shutil.copytree(save_dir, best_ckpt_dir)
                                        early_stopper.best_ckpt_copy = str(best_ckpt_dir)
                                        print(f"[EarlyStopping] Best checkpoint copied to {best_ckpt_dir}")

                                    early_stopper.save(stopped=should_stop)
                                    wandb.log(early_stopper.log_dict(es_train_acc), step=gradient_step_idx)

                        vla_module.train()
                        barrier()

                    # Propagate the early-stopping decision from rank 0 to every rank (once per checkpoint).
                    if distributed_state.use_distributed:
                        dist.broadcast(stop_training_flag, src=0)

                    if stop_training_flag.item() == 1:
                        if distributed_state.is_main_process:
                            print(f"Early stopping triggered at step {gradient_step_idx}. Stopping training...")
                        break
            # Stop training when reaching maximum steps.
            if gradient_step_idx == cfg.max_steps:
                print(f"Max step {cfg.max_steps} reached! Stopping training...")
                break

    # Final summary: which checkpoint to use (lowest raw L1), regardless of how the run ended.
    if distributed_state.is_main_process and cfg.early_stopping_enabled:
        if early_stopper.best_ckpt_copy is not None:
            print(
                f"[EarlyStopping] Training finished. BEST checkpoint: step {early_stopper.best_raw_step} "
                f"(raw L1={early_stopper.best_raw_l1:.5f}) -> {early_stopper.best_ckpt_copy}"
            )
        else:
            print("[EarlyStopping] Training finished, but no checkpoint was evaluated (no best checkpoint recorded).")

class CenterCropBatchTransform(RLDSBatchTransform):
    """Validation transform: same 90%-area center crop used at deployment (prepare_rgb)."""
    def __call__(self, rlds_batch):
        img = Image.fromarray(rlds_batch["observation"]["image_primary"][0])
        side = np.sqrt(0.9)
        off = (1.0 - side) / 2.0 * img.size[0]
        box = (off, off, off + side * img.size[0], off + side * img.size[1])
        img = img.resize(img.size, Image.BILINEAR, box=box)
        rlds_batch["observation"]["image_primary"] = np.asarray(img)[None]
        return super().__call__(rlds_batch)

# Dataset Wrapper.
# With this we can create mixed dataset directly at run time!
class MixedRLDSDataset(IterableDataset):
    def __init__(
        self,
        data_root_dirs,
        dataset_name,
        weights,
        batch_transform,
        resize_resolution,
        shuffle_buffer_size,
        image_aug,
        train=True,
        num_shards=1,
        shard_index=0,
    ):
        super().__init__()
        self.datasets = []

        if len(data_root_dirs) != len(weights):
            raise ValueError(f"Number of dataset root ({len(data_root_dirs)}) does not match number of weights ({len(weights)})")

        if not weights or any(w < 0 for w in weights) or sum(weights) <= 0:
            raise ValueError(f"Invalid dataset weights: {weights}")
        
        self.weights = [float(w) / sum(weights) for w in weights]
        self.batch_transform = batch_transform
        self.num_shards = num_shards
        self.shard_index = shard_index

        for root_dir in data_root_dirs:
            ds = RLDSDataset(
                Path(root_dir),
                dataset_name,
                batch_transform,
                resize_resolution,
                shuffle_buffer_size,
                train,
                image_aug
            )
            self.datasets.append(ds)

        self.dataset_statistics = self.datasets[0].dataset_statistics

    def num_transitions(self) -> int:
        # Sum of the transition counts reported by each RLDS source.
        # This is the full selected RLDS split, not the per-GPU shard or
        # the number of batches actually evaluated at each checkpoint.
        return sum(int(getattr(ds, "dataset_length", 0)) for ds in self.datasets)

    def __iter__(self):
        tf_datasets = [ds.dataset for ds in self.datasets]

        if self.num_shards > 1:
            tf_datasets = [ds.shard(
                num_shards=self.num_shards,
                index=self.shard_index
            )
            for ds in tf_datasets]

        mixed_tf_dataset = tf.data.Dataset.sample_from_datasets(
            tf_datasets,
            weights=self.weights,
            stop_on_empty_dataset=True
        )

        for sample in mixed_tf_dataset.as_numpy_iterator():
            yield self.batch_transform(sample)

def audit_rlds_validation_provenance(
    root_dir,
    dataset_name,
    num_episodes=5,
):
    root_dir = Path(root_dir).expanduser().resolve()

    builder = tfds.builder(
        dataset_name,
        data_dir=str(root_dir),
    )

    if "val" not in builder.info.splits:
        raise RuntimeError(
            f"[Validation Audit] Split 'val' non disponibile in {root_dir}"
        )

    expected_count = builder.info.splits["val"].num_examples

    print("\n" + "=" * 65)
    print("VALIDATION PROVENANCE AUDIT")
    print("=" * 65)
    print(f"Dataset       : {dataset_name}")
    print(f"TFDS root     : {root_dir}")
    print(f"Expected split: val")
    print(f"Expected episodes: {expected_count}")

    dataset = builder.as_dataset(
        split="val",
        shuffle_files=False,
    )

    checked = 0

    for episode in tfds.as_numpy(dataset.take(num_episodes)):
        metadata = episode["episode_metadata"]

        file_path = metadata["file_path"]
        demo_name = metadata["demo_name"]

        if isinstance(file_path, bytes):
            file_path = file_path.decode("utf-8")

        if isinstance(demo_name, bytes):
            demo_name = demo_name.decode("utf-8")

        if Path(file_path).name != "val.hdf5":
            raise RuntimeError(
                f"[Validation Audit] Provenienza errata: {file_path}"
            )

        print(f"Episode {checked + 1}: {demo_name}")
        print(f"  Source: {file_path}")

        checked += 1

    if checked == 0:
        raise RuntimeError("[Validation Audit] Nessun episodio letto!")

    print(f"\nVerified episodes: {checked}/{num_episodes}")
    print("[Validation Audit] Provenance check PASSED.")
    print("=" * 65 + "\n")

def print_rlds_dataset_report(
    data_root_dirs,
    dataset_name,
    weights,
    split,
    image_aug,
    is_main_process=True,
):
    """Print and validate the exact TFDS split configured for an RLDS loader."""

    if len(data_root_dirs) != len(weights):
        raise ValueError(
            f"Number of dataset roots ({len(data_root_dirs)}) "
            f"does not match weights ({len(weights)})."
        )

    if split not in ("train", "val"):
        raise ValueError(f"Unsupported split: {split}")

    if is_main_process:
        print("\n" + "=" * 65)
        print(f" P-ROB3 DATASET REPORT - {split.upper()}")
        print("=" * 65)

    total_episodes = 0

    for root_dir, weight in zip(data_root_dirs, weights):
        root_dir = Path(root_dir).expanduser().resolve()

        if not root_dir.is_dir():
            raise FileNotFoundError(
                f"RLDS source directory not found: {root_dir}"
            )

        # Same TFDS lookup convention used by OpenVLA.
        builder = tfds.builder(
            dataset_name,
            data_dir=str(root_dir),
        )

        available_splits = list(builder.info.splits.keys())

        if split not in available_splits:
            raise RuntimeError(
                f"Required split '{split}' not found in {root_dir}. "
                f"Available splits: {available_splits}"
            )

        train_count = (
            builder.info.splits["train"].num_examples
            if "train" in available_splits else 0
        )

        val_count = (
            builder.info.splits["val"].num_examples
            if "val" in available_splits else 0
        )

        selected_count = builder.info.splits[split].num_examples
        total_episodes += selected_count

        if is_main_process:
            print(f"\nSource          : {root_dir.name}")
            print(f"Dataset         : {dataset_name}")
            print(f"TFDS directory  : {builder.data_dir}")
            print(f"Available splits: {available_splits}")
            print(f"Train episodes : {train_count}")
            print(f"Val episodes   : {val_count}")
            print(f"SELECTED SPLIT : {split}")
            print(f"Selected episodes: {selected_count}")
            print(f"Mixture weight : {weight:.3f}")
            print(f"Image augment. : {'enabled' if image_aug else 'disabled'}")

    if is_main_process:
        print("\n" + "-" * 65)
        print(f"TOTAL {split.upper()} EPISODES: {total_episodes}")
        print("=" * 65 + "\n")

    return total_episodes

if __name__ == "__main__":
    finetune()