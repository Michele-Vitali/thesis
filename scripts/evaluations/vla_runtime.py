"""
vla_runtime.py  (put it next to vla_server.py, e.g. scripts/evaluations/)

Shared OpenVLA runtime used by the online server (vla_server.py) and by the offline evaluation
(dataloader_offline_eval.py).

Key idea: the 7B base model is loaded ONCE. To evaluate another checkpoint we restore the pristine base weights and
merge the next LoRA adapter into them (a few seconds) instead of killing the process and re-loading ~15 GB from disk
for every checkpoint.
"""

import json
import os
import threading
import time
import types
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from PIL import Image
from transformers import AutoModelForVision2Seq, AutoProcessor

import scripts.expert.settings as settings

# === Prompt (moved here from vla_server.py so that both server and offline eval use the same one) ===
SYSTEM_PROMPT = (
    "A chat between a curious user and an artificial intelligence assistant. "
    "The assistant gives helpful, detailed, and polite answers to the user's questions."
)


def get_openvla_prompt(instruction: str, openvla_path: str | Path) -> str:
    if "v01" in str(openvla_path):
        return f"{SYSTEM_PROMPT} USER: What action should the robot take to {instruction.lower()}? ASSISTANT:"
    else:
        return f"In: What action should the robot take to {instruction.lower()}?\nOut:"


def load_norm_stats(adapter_path, base_path) -> dict:
    """Same lookup logic that used to live in OpenVLAServer._load_norm_stats."""
    candidates = []
    if adapter_path is not None:
        adapter_path = Path(adapter_path)
        exp_id = adapter_path.name.rsplit("--", 1)[0]
        candidates += [adapter_path / "dataset_statistics.json",
                       settings.runs_root / exp_id / "dataset_statistics.json"]

    if os.path.isdir(base_path):
        candidates.append(Path(base_path) / "dataset_statistics.json")

    for p in candidates:
        if p.is_file():
            with open(p) as f:
                stats = json.load(f)
            print(f"[OK] Dataset statistics loaded from: {p}")
            return stats

    raise RuntimeError("No dataset_statistics.json found. Looked in:\n " + "\n ".join(map(str, candidates)))


class SwappableVLA:
    """OpenVLA base model + one merged LoRA adapter at a time, with fast adapter swapping."""

    def __init__(self, openvla_path: str | Path, attn_implementation: str | None = "flash_attention_2",
                 backup_device: str = "cpu"):
        """
        backup_device: where the pristine copy of the base weights is kept (~15 GB for a 7B model in bf16).
                       "cpu" needs ~15 GB of RAM; "cuda" is faster to restore but needs ~15 GB of extra VRAM.
        """
        self.openvla_path = openvla_path
        self.device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        self.lock = threading.RLock()       # swap and predict must never run at the same time
        self.adapter_path: Path | None = None
        self._dirty = False                 # True when the current weights contain a merged adapter

        self.processor = AutoProcessor.from_pretrained(openvla_path, trust_remote_code=True)
        self.vla = AutoModelForVision2Seq.from_pretrained(
            openvla_path,
            attn_implementation=attn_implementation,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
            device_map={"": str(self.device)},
        )
        self.vla.eval()
        self._enable_batched_generation()

        # Pristine copy of the base weights. Merging a LoRA into bf16 weights and then "un-merging" it is NOT exactly
        # reversible (rounding errors would accumulate over many checkpoints), so we restore from this copy instead.
        print(f"[Runtime] Saving a pristine copy of the base weights on {backup_device}...")
        self._backup = {k: v.detach().to(backup_device, copy=True) for k, v in self.vla.state_dict().items()}

    def _enable_batched_generation(self) -> None:
        """
        The HF OpenVLA code (modeling_prismatic.py) raises "Generation with batch size > 1 is not currently
        supported!" inside prepare_inputs_for_generation. That guard is the ONLY thing that blocks batching:
        forward() already handles batches (the fine-tuning code uses it). Here we replace that method with the same
        logic minus the guard. For batch size 1 the behaviour is identical to the original.
        """
        def prepare_inputs_for_generation(model, input_ids, past_key_values=None, inputs_embeds=None,
                                          pixel_values=None, attention_mask=None, **kwargs):
            # With a KV cache only the last (unprocessed) token is fed.
            if past_key_values is not None:
                input_ids = input_ids[:, -1:]

            # inputs_embeds are only used at the first generation step.
            if inputs_embeds is not None and past_key_values is None:
                model_inputs = {"inputs_embeds": inputs_embeds}
            else:
                model_inputs = {"input_ids": input_ids}

            model_inputs.update({
                "attention_mask": attention_mask,
                "pixel_values": pixel_values,
                "past_key_values": past_key_values,
                "use_cache": kwargs.get("use_cache"),
            })
            return model_inputs

        self.vla.prepare_inputs_for_generation = types.MethodType(prepare_inputs_for_generation, self.vla)

    # ------------------------------------------------------------------ adapter handling
    def swap(self, adapter_path: str | Path | None) -> None:
        """Make the model = base + `adapter_path` (merged). None => plain base model."""
        adapter_path = Path(adapter_path) if adapter_path is not None else None
        with self.lock:
            t0 = time.monotonic()

            # 1) Back to pristine base weights (skipped the very first time).
            if self._dirty:
                self.vla.load_state_dict(self._backup)
                self._dirty = False

            # 2) PEFT warns/merges configs if the module still carries a previous `peft_config`.
            if hasattr(self.vla, "peft_config"):
                try:
                    del self.vla.peft_config
                except Exception:
                    pass

            # 3) Merge the new adapter in place (merge_and_unload returns the same underlying base module).
            if adapter_path is not None:
                print(f"[Swap] Merging adapter: {adapter_path}")
                peft_model = PeftModel.from_pretrained(self.vla, str(adapter_path))
                self.vla = peft_model.merge_and_unload()
                self._dirty = True
                del peft_model

            # 4) The un-normalization statistics belong to the checkpoint's training run.
            stats = load_norm_stats(adapter_path, self.openvla_path)
            if settings.unnorm_key not in stats:
                raise RuntimeError(f"unnorm_key '{settings.unnorm_key}' not in {list(stats)}")
            self.vla.norm_stats = stats

            self._enable_batched_generation()
            self.adapter_path = adapter_path
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            name = adapter_path.name if adapter_path else Path(str(self.openvla_path)).name
            print(f"[Swap] Ready: {name} ({time.monotonic() - t0:.1f}s)")

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def predict_single_official(self, image: np.ndarray, instruction: str, unnorm_key: str) -> np.ndarray:
        """Exactly what the old server did: the official OpenVLA predict_action on ONE image."""
        prompt = get_openvla_prompt(instruction, self.openvla_path)
        inputs = self.processor(prompt, Image.fromarray(image).convert("RGB")).to(self.device, dtype=torch.bfloat16)
        return self.vla.predict_action(**inputs, unnorm_key=unnorm_key, do_sample=False)

    @torch.no_grad()
    def predict_batch(self, images: list, instructions: list[str] | str, unnorm_key: str) -> np.ndarray:
        """
        Batched version of OpenVLA.predict_action -> array (B, action_dim) of un-normalized actions.
        The official method only supports B=1 (it concatenates a (1,1) token and decodes generated_ids[0]).
        Frames that share the same instruction are processed together (identical prompts => no padding needed).
        """
        if isinstance(instructions, str):
            instructions = [instructions] * len(images)

        with self.lock:
            out = None
            for instr in dict.fromkeys(instructions):                      # unique, order preserved
                idx = [i for i, x in enumerate(instructions) if x == instr]
                acts = self._predict_same_prompt([images[i] for i in idx], instr, unnorm_key)
                if out is None:
                    out = np.zeros((len(images), acts.shape[1]), dtype=np.float32)
                out[idx] = acts
            return out

    def _predict_same_prompt(self, images: list, instruction: str, unnorm_key: str) -> np.ndarray:
        prompt = get_openvla_prompt(instruction, self.openvla_path)
        pil = [Image.fromarray(np.asarray(im, dtype=np.uint8)).convert("RGB") for im in images]
        inputs = self.processor([prompt] * len(pil), pil, return_tensors="pt").to(self.device, dtype=torch.bfloat16)

        inputs = dict(inputs)
        input_ids = inputs.pop("input_ids")
        # Same trick as the official method: the training prompts end with the special empty token (29871).
        if not torch.all(input_ids[:, -1] == 29871):
            pad = torch.full((input_ids.shape[0], 1), 29871, dtype=input_ids.dtype, device=input_ids.device)
            input_ids = torch.cat([input_ids, pad], dim=1)

        action_dim = self.vla.get_action_dim(unnorm_key)
        generated = self.vla.generate(input_ids, max_new_tokens=action_dim, do_sample=False, **inputs)

        # Last `action_dim` generated tokens of EVERY row -> normalized continuous actions in [-1, 1].
        token_ids = generated[:, -action_dim:].cpu().numpy()
        normalized = self.vla.action_tokenizer.decode_token_ids_to_actions(token_ids)

        # Un-normalize (same formula as the official method, vectorized over the batch).
        stats = self.vla.get_action_stats(unnorm_key)
        low, high = np.asarray(stats["q01"]), np.asarray(stats["q99"])
        mask = np.asarray(stats.get("mask", np.ones_like(low, dtype=bool)))
        return np.where(mask, 0.5 * (normalized + 1) * (high - low) + low, normalized)