"""
evaluate_checkpoints.py - Offline evaluation of ALL the checkpoints of a training run, plus the zero-shot baseline.

Pipeline: pick a dataset split and a training run -> preprocess the frames once in RAM -> evaluate every
LoRA checkpoint (and OpenVLA without adapter as baseline) on one or more GPUs -> save per-checkpoint metrics
(offline_metrics.save_metrics + a per-episode JSON with bootstrap CIs) -> save evaluations/run_summary_*.json
and the final plots (metrics across checkpoints, per-DoF errors, zero-shot vs fine-tuned).
Already evaluated checkpoints are reloaded from their JSON (--skip_done) when dataset, split, stride and max_demos match.

Usage:
    python evaluate_checkpoints.py --run <run_name> --dataset <dataset_name> [--split val] [--stride 2] [--num_gpus 2]
Without --run / --dataset the run and the dataset are chosen from an interactive menu.
"""

import os
os.environ["USE_TF"] = "0"  # Silence the TensorFlow warnings

import argparse
import contextlib
import hashlib
import io
import json
import multiprocessing as mp
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

import scripts.expert.settings as settings
from scripts.evaluations.vla_runtime import SwappableVLA
from scripts.metrics.offline_metrics import compute_metrics, save_metrics


ZERO_SHOT_NAME = "openvla_zero_shot"  # folder in evaluations/ where the baseline is saved/cached
DOF_LABELS = [r"$\Delta x$", r"$\Delta y$", r"$\Delta z$", r"$\Delta r_x$", r"$\Delta r_y$", r"$\Delta r_z$"]
DOF_COLORS = ["#2563EB", "#0891B2", "#059669", "#7C3AED", "#D97706", "#DC2626"]
MODEL_ATTRS = ("model", "vla", "peft_model", "policy")  # where SwappableVLA may keep the wrapped model


# --------------------------------------------------------------------------- preprocessing & RAM cache
def prepare_frame(image: np.ndarray, jpeg: bool = True, out_size: int = 224, area_scale: float = 0.9) -> np.ndarray:
    """Same preprocessing as the ONLINE evaluation (JPEG round-trip, resize, center crop of `area_scale`)."""
    image = np.asarray(image, dtype=np.uint8)
    if jpeg:
        buf = io.BytesIO()
        Image.fromarray(image).save(buf, format="JPEG", quality=settings.eval_jpeg_quality)
        image = np.asarray(Image.open(buf).convert("RGB"))

    side = np.sqrt(area_scale)
    off = (1.0 - side) / 2.0
    pil = Image.fromarray(image).resize((out_size, out_size), Image.LANCZOS)
    box = (off * out_size, off * out_size, (off + side) * out_size, (off + side) * out_size)
    pil = pil.resize((out_size, out_size), Image.BILINEAR, box=box)
    return np.ascontiguousarray(np.asarray(pil))


def load_preprocessed_dataset(hdf5_path: Path, max_demos: int | None = None, stride: int = 1) -> dict:
    """
    Loads and preprocesses the frames in RAM only once, before looping over the N checkpoints,
    so the same work is not repeated for every checkpoint.
    """
    stride = max(1, int(stride))
    images, instructions, gt_actions, demo_names = [], [], [], []

    with h5py.File(hdf5_path, "r") as f:
        demos = sorted(f["data"].keys())[:max_demos]

        for demo_name in tqdm(demos, desc="Preprocessing dataset (1x)", leave=False):
            grp = f["data"][demo_name]
            actions = np.asarray(grp["actions_openvla"], dtype=np.float32)
            rgb = grp["obs"]["agentview_rgb"]
            instruction = grp.attrs["language_instruction"]
            if isinstance(instruction, bytes):
                instruction = instruction.decode("utf-8")

            for t in range(0, len(actions), stride):
                images.append(prepare_frame(rgb[t]))
                instructions.append(instruction)
                gt_actions.append(actions[t])
                demo_names.append(demo_name)

    return {
        "images": images,
        "instructions": instructions,
        "gt_actions": np.stack(gt_actions).astype(np.float32) if gt_actions else np.empty((0, 7), dtype=np.float32),
        "demo_names": demo_names,
        "stride": stride,
        "max_demos": max_demos,
    }


# --------------------------------------------------------------------------- dataset, run & checkpoint discovery
def _sort_key(r: dict) -> tuple:
    """Sorts checkpoints by increasing step (unknown steps last), then by name."""
    return (r["step"] is None, r["step"] or 0, r["name"])


def _extract_step(name: str) -> int | None:
    m = re.search(r"(?:chkpt|step)[_-]?(\d+)", name)
    return int(m.group(1)) if m else None


def _extract_run_tag(name: str) -> str:
    m = re.search(r"--([^-]+(?:-[^-]+)*)--image_aug", name)
    if m:
        return m.group(1)
    cleaned = re.sub(r"[_-]?(?:chkpt|step)[_-]?\d+$", "", name)
    return cleaned or name


def discover_training_runs(adapters_dir: Path) -> dict[str, list[dict]]:
    """Groups all the valid checkpoints in `adapters_dir` by training run, ordered by increasing step."""
    runs: dict[str, list[dict]] = {}
    for p in adapters_dir.iterdir():
        if not p.is_dir() or not (p / "adapter_config.json").is_file():
            continue
        tag = _extract_run_tag(p.name)
        runs.setdefault(tag, []).append({
            "run": tag,
            "name": p.name,
            "path": p.resolve(),
            "step": _extract_step(p.name),
            "mtime": p.stat().st_mtime,
        })

    for ckpts in runs.values():
        ckpts.sort(key=_sort_key)

    # Most recently modified run first.
    return dict(sorted(runs.items(), key=lambda kv: max(m["mtime"] for m in kv[1]), reverse=True))


def select_run_checkpoints(adapters_dir: Path, run_query: str | None) -> tuple[str, list[dict]]:
    """Selects a training run (from --run or an interactive menu) and returns all its checkpoints."""
    runs = discover_training_runs(adapters_dir)
    if not runs:
        raise RuntimeError(f"No valid checkpoint found in: {adapters_dir}")

    if run_query:
        if run_query in runs:
            return run_query, runs[run_query]
        matched = [tag for tag in runs if run_query in tag]
        if len(matched) == 1:
            return matched[0], runs[matched[0]]
        if len(matched) > 1:
            runs = {tag: runs[tag] for tag in matched}  # ambiguous: let the user choose among the matches
        else:
            # --run can also be the full name/path of a checkpoint folder: use the longest run tag contained in it.
            contained = [tag for tag in runs if tag in Path(run_query).name]
            if not contained:
                raise ValueError(f"No training run matches '{run_query}'. Available: {list(runs)}")
            tag = max(contained, key=len)
            return tag, runs[tag]

    run_list = list(runs.items())
    print("=" * 68)
    print("Available training runs:")
    for i, (tag, ckpts) in enumerate(run_list):
        steps = [c["step"] for c in ckpts if c["step"] is not None]
        if len(steps) >= 2:
            span = f"{steps[0] // 1000}k -> {steps[-1] // 1000}k"
        else:
            span = f"{steps[0]} step" if steps else "no step"
        print(f"[{i}] {tag}  ({len(ckpts)} checkpoints: {span})")

    choice = input("\nChosen training run index (Enter => Latest): ").strip()
    idx = int(choice) if choice else 0
    if not 0 <= idx < len(run_list):
        raise ValueError("Invalid training run index!")
    return run_list[idx]


def select_dataset(hdf5_root: Path, split: str, query: str | None) -> tuple[Path, Path]:
    """Selects the dataset (from --dataset or an interactive menu). Returns (dataset_dir, split_file)."""
    filename = f"{split}.hdf5"
    available = sorted(
        [p for p in hdf5_root.iterdir()
         if p.is_dir() and ((p / "splits" / filename).is_file() or (p / filename).is_file())],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not available:
        raise RuntimeError(f"No dataset with {filename} was found!")

    print("=" * 68)
    print("Available datasets:")
    for i, p in enumerate(available):
        print(f"[{i}] {p.name}")

    if query:
        matches = [i for i, p in enumerate(available) if query in p.name]
        if len(matches) != 1:
            raise ValueError(f"--dataset '{query}' matches {len(matches)} datasets "
                             f"(exactly 1 is needed): {[available[i].name for i in matches]}")
        idx = matches[0]
        print(f"\nDataset chosen by --dataset: [{idx}] {available[idx].name}")
    else:
        choice = input("\nChosen dataset index (Enter => Latest): ").strip()
        idx = int(choice) if choice else 0
    if not 0 <= idx < len(available):
        raise ValueError("Invalid dataset index!")

    dataset_dir = available[idx]
    split_file = dataset_dir / "splits" / filename
    if not split_file.is_file():
        split_file = dataset_dir / filename
    return dataset_dir, split_file


# --------------------------------------------------------------------------- statistics
def flatten(d: dict, prefix: str = "") -> dict:
    """{'arm': {'mae': 0.1}} -> {'arm.mae': 0.1}. Keeps only the scalar leaves."""
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flatten(v, f"{prefix}{k}."))
        elif isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
            out[f"{prefix}{k}"] = float(v)
    return out


def bootstrap_ci(x: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% CI of the mean, resampling the episodes with replacement."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    lo, hi = np.percentile(x[idx].mean(axis=1), [2.5, 97.5])
    return float(lo), float(hi)


def summarize(rows: dict) -> dict:
    """rows: {episode: {metric: value}} -> {metric: {mean, std, ci95, n}}."""
    out = {}
    for k in sorted({k for r in rows.values() for k in r}):
        x = np.array([r[k] for r in rows.values() if k in r and np.isfinite(r[k])], dtype=float)
        if len(x) == 0:
            continue
        out[k] = {
            "mean": float(x.mean()),
            "std": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
            "ci95": list(bootstrap_ci(x)),
            "n": int(len(x)),
        }
    return out


def per_episode_metrics(gt: np.ndarray, pred: np.ndarray, demos: list[str]) -> dict:
    demos_arr = np.asarray(demos)
    rows = {}
    for d in dict.fromkeys(demos):
        mask = demos_arr == d
        try:
            rows[d] = flatten(compute_metrics(gt[mask], pred[mask]))
        except Exception as e:
            print(f"  [!] Metrics could not be computed for {d}: {e}")
    return rows


def _result_item(m: dict, pooled: dict, summary: dict, dof_mae=None, dof_rmse=None) -> dict:
    """The record kept in memory (and in run_summary_*.json) for one evaluated model."""
    item = {
        "run": m["run"],
        "name": m["name"],
        "path": str(m["path"]) if m["path"] is not None else None,
        "step": m["step"],
        "zero_shot": bool(m.get("zero_shot", False)),
        "pooled": pooled,
        "episode_summary": summary,
    }
    if dof_mae is not None and dof_rmse is not None:
        item["dof_mae"], item["dof_rmse"] = dof_mae, dof_rmse
    return item


def load_cached_result(m: dict, evals_root: Path, dataset_name: str, split: str, stride: int, max_demos) -> dict | None:
    """Returns the saved result of an already evaluated model if it used the same dataset/split/stride/max_demos."""
    ep_dir = evals_root / m["name"]
    ep_json = ep_dir / f"offline_per_episode_{dataset_name}_{split}.json"
    if not ep_json.is_file():  # legacy file name (without dataset): valid only if the dataset matches
        ep_json = ep_dir / f"offline_per_episode_{split}.json"
    if not ep_json.is_file():
        return None
    try:
        cached = json.loads(ep_json.read_text(encoding="utf-8"))
        if (cached.get("dataset") == dataset_name
                and cached.get("stride", 1) == stride
                and cached.get("max_demos") == max_demos
                and "pooled" in cached and "summary" in cached):
            return _result_item(m, cached["pooled"], cached["summary"], cached.get("dof_mae"), cached.get("dof_rmse"))
    except Exception:
        pass
    return None


# --------------------------------------------------------------------------- zero-shot (base model, no adapter)
def _zero_shot_context(host, adapter_loaded: bool):
    """
    Returns a context manager inside which SwappableVLA behaves as the base OpenVLA (no LoRA adapter).

    Attempts, in order:
      1) a native method of `host` (`disable_adapter()` / `zero_shot()`) that is a context manager;
      2) PEFT's `disable_adapter()` on the wrapped model (host.model / host.vla / host.peft_model / host.policy);
      3) if no adapter has been loaded yet in this process, the model already is the base one.
    Otherwise raises an explicit error (an equivalent method must then be exposed by SwappableVLA).
    """
    for attr in ("disable_adapter", "zero_shot"):
        fn = getattr(host, attr, None)
        if callable(fn):
            cm = fn()
            if hasattr(cm, "__enter__"):
                return cm
    for attr in MODEL_ATTRS:
        fn = getattr(getattr(host, attr, None), "disable_adapter", None)
        if callable(fn):
            return fn()
    if not adapter_loaded:
        return contextlib.nullcontext()
    raise RuntimeError(
        "Cannot get the base model from SwappableVLA after an adapter has been loaded. "
        "Add a `disable_adapter()` context manager in scripts/evaluations/vla_runtime.py "
        "(e.g. `return self.model.disable_adapter()` if the model is a PeftModel)."
    )


def find_dataset_statistics(models: list[dict]) -> Path | None:
    """
    Looks for `dataset_statistics.json` (the norm_stats of YOUR dataset saved by the fine-tuning) inside the
    checkpoints of the run (or their parent folder), starting from the last checkpoint.
    """
    for m in reversed(models):
        if m.get("path") is None:
            continue
        ckpt = Path(m["path"])
        for cand in (ckpt / "dataset_statistics.json", ckpt.parent / "dataset_statistics.json"):
            if cand.is_file():
                return cand
        hits = sorted(ckpt.glob("**/dataset_statistics.json"))
        if hits:
            return hits[0]
    return None


def _candidate_models(host) -> list:
    """Possible model objects inside SwappableVLA (PEFT wrappers unwrapped) that may hold `norm_stats`."""
    cands = []

    def add(o):
        if o is not None and all(o is not c for c in cands):
            cands.append(o)

    for attr in (*MODEL_ATTRS, "base_model"):
        o = getattr(host, attr, None)
        add(o)
        if o is None:
            continue
        get_base = getattr(o, "get_base_model", None)
        if callable(get_base):
            try:
                add(get_base())
            except Exception:
                pass
        inner = getattr(o, "base_model", None)
        add(inner)
        add(getattr(inner, "model", None))
    add(host)
    return cands


def ensure_norm_stats(host, unnorm_key: str, stats_path: str | None, tag: str = "") -> None:
    """
    Makes sure the BASE model knows `unnorm_key`: if missing, registers the statistics of the custom dataset
    (read from dataset_statistics.json) in `norm_stats`, exactly as the fine-tuned checkpoints have them.
    This way the zero-shot actions are de-normalized with the SAME statistics as the fine-tuned models.
    """
    holders = [o for o in _candidate_models(host) if isinstance(getattr(o, "norm_stats", None), dict)]
    if holders and all(unnorm_key in o.norm_stats for o in holders):
        return  # already present (e.g. SwappableVLA injects it by itself)

    if not stats_path:
        raise RuntimeError(
            f"{tag}unnorm_key '{unnorm_key}' is missing in the base model and no dataset_statistics.json was found "
            f"in the checkpoints. Pass --dataset_stats /path/to/dataset_statistics.json"
        )
    stats = json.loads(Path(stats_path).read_text(encoding="utf-8"))
    if unnorm_key not in stats:
        raise RuntimeError(f"{tag}'{unnorm_key}' is not in {stats_path} (available keys: {list(stats)})")
    if not holders:
        raise RuntimeError(
            f"{tag}Cannot find `norm_stats` inside SwappableVLA: expose the attribute (e.g. `self.model.norm_stats`) "
            f"or register the statistics manually before the zero-shot evaluation."
        )
    for o in holders:
        o.norm_stats.update(stats)
    print(f"{tag}[Zero-shot] norm_stats of dataset '{unnorm_key}' registered on the base model from {stats_path}")


def make_zero_shot_entry(run_tag: str, models: list[dict], args) -> dict:
    """The pseudo-model entry describing the zero-shot baseline."""
    unnorm_key = args.zero_shot_unnorm_key or settings.unnorm_key
    stats_path = args.dataset_stats or find_dataset_statistics(models)
    name = ZERO_SHOT_NAME
    if stats_path:
        # The baseline depends on the de-normalization statistics: separate cache for each set of statistics.
        try:
            entry = json.loads(Path(stats_path).read_text(encoding="utf-8"))[unnorm_key]
            name += "_" + hashlib.sha1(json.dumps(entry, sort_keys=True).encode()).hexdigest()[:8]
        except (OSError, KeyError, ValueError):
            pass
    return {
        "run": run_tag,
        "name": name,
        "path": None,
        "step": 0,
        "mtime": 0.0,
        "zero_shot": True,
        "unnorm_key": unnorm_key,
        "stats_path": str(stats_path) if stats_path else None,
    }


# --------------------------------------------------------------------------- worker evaluation (1 or N GPUs)
def _eval_checkpoint_shard(
    gpu_id: int | None,
    shard_models: list[dict],
    cached_data: dict,
    dataset_name: str,
    split: str,
    thesis_root_str: str,
    per_model_plots: bool,
) -> list[dict]:
    """
    Loads SwappableVLA once on the assigned GPU, evaluates all the checkpoints of the shard by swapping
    the adapter sequentially, and computes all the statistics of each checkpoint.
    """
    if gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    thesis_root = Path(thesis_root_str)
    images, instructions = cached_data["images"], cached_data["instructions"]
    all_gt, all_demos = cached_data["gt_actions"], cached_data["demo_names"]

    host = SwappableVLA(settings.openvla_path)
    tag_prefix = f"[GPU {gpu_id}] " if gpu_id is not None else ""
    shard_results = []
    adapter_loaded = False

    # The zero-shot baseline must be evaluated first in its shard (before any adapter swap).
    for m in sorted(shard_models, key=lambda m: not m.get("zero_shot", False)):
        is_zs = bool(m.get("zero_shot", False))
        step_lbl = "ZERO-SHOT" if is_zs else (f"step {m['step']}" if m["step"] is not None else m["name"])
        print(f"{tag_prefix}Evaluating {step_lbl} ({m['name']})...")
        unnorm_key = m.get("unnorm_key") or settings.unnorm_key

        if is_zs:
            ensure_norm_stats(host, unnorm_key, m.get("stats_path"), tag_prefix)
            model_ctx = _zero_shot_context(host, adapter_loaded)
        else:
            host.swap(m["path"])
            adapter_loaded = True
            model_ctx = contextlib.nullcontext()

        t0 = time.time()
        with model_ctx, torch.inference_mode():
            preds = [
                host.predict_single_official(im, ins, unnorm_key)
                for im, ins in tqdm(zip(images, instructions), total=len(images),
                                    desc=f"{tag_prefix}{step_lbl}", leave=False)
            ]
        all_pred = np.stack(preds).astype(np.float32)
        elapsed = time.time() - t0

        metrics = compute_metrics(all_gt, all_pred)
        results_dir = thesis_root / "evaluations" / m["name"]
        save_metrics(m["name"], dataset_name, split, metrics, results_dir)

        pooled = flatten(metrics)
        rows = per_episode_metrics(all_gt, all_pred, all_demos)
        summary = summarize(rows)
        err = all_pred[:, :6] - all_gt[:, :6]
        dof_mae = np.abs(err).mean(axis=0).tolist()
        dof_rmse = np.sqrt(np.mean(err ** 2, axis=0)).tolist()

        # The file name includes the dataset: evaluating the same checkpoint on different datasets does NOT overwrite.
        results_dir.mkdir(parents=True, exist_ok=True)
        (results_dir / f"offline_per_episode_{dataset_name}_{split}.json").write_text(
            json.dumps(
                {
                    "dataset": dataset_name,
                    "split": split,
                    "stride": cached_data["stride"],
                    "max_demos": cached_data["max_demos"],
                    "pooled": pooled,
                    "per_episode": rows,
                    "summary": summary,
                    "dof_mae": dof_mae,
                    "dof_rmse": dof_rmse,
                },
                indent=4,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        if per_model_plots:
            plots_dir = results_dir / f"plots_{dataset_name}_{split}"
            plots_dir.mkdir(parents=True, exist_ok=True)
            plot_single_checkpoint_summary(metrics, summary, m["name"], dataset_name, split, plots_dir)

        print(f"{tag_prefix}Completed {step_lbl} in {elapsed:.1f}s ({len(images) / max(elapsed, 1e-6):.1f} FPS)")
        shard_results.append(_result_item(m, pooled, summary, dof_mae, dof_rmse))

    del host
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return shard_results


# --------------------------------------------------------------------------- plotting helpers
def _apply_thesis_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "savefig.bbox": "tight",
    })


def _plottable_keys(flat_metrics: dict, summary: dict) -> list[str]:
    excluded = {"num_frames", "num_episodes", "n_frames", "n_episodes"}
    keys = dict.fromkeys([*flat_metrics, *summary])
    return [k for k in keys if k.split(".")[-1] not in excluded]


def _common_keys(baseline: dict, finetuned: list[dict]) -> list[str]:
    """Metrics available both in the baseline and in the fine-tuned results."""
    keys = _plottable_keys(baseline.get("pooled", {}), baseline.get("episode_summary", {}))
    return [k for k in keys if k in finetuned[0].get("pooled", {})]


def _group_color(key: str) -> str:
    palette = {
        "arm": "#2563EB",
        "translation": "#2563EB",
        "rotation": "#7C3AED",
        "gripper": "#059669",
        "overall": "#D97706",
        "action": "#0891B2",
    }
    return palette.get(key.split(".")[0].lower(), "#4F46E5")


def _is_higher_better(key: str) -> bool:
    return any(tok in key.lower() for tok in ("acc", "f1", "prec", "rec", "r2", "score", "success"))


def _metric_stat(r: dict, key: str) -> tuple[float, float, float]:
    """(per-episode mean, ci_lo, ci_hi) of a metric; falls back to the pooled value if there is no summary."""
    ep_s = r.get("episode_summary", {})
    if key in ep_s:
        return ep_s[key]["mean"], ep_s[key]["ci95"][0], ep_s[key]["ci95"][1]
    v = r.get("pooled", {}).get(key, np.nan)
    return v, v, v


def _x_axis(ordered: list[dict]) -> tuple[np.ndarray, str, bool]:
    """x values (steps in thousands, or checkpoint indices if some step is unknown), axis label, has_steps."""
    has_steps = all(r["step"] is not None for r in ordered)
    if has_steps:
        return np.array([r["step"] / 1000.0 for r in ordered], dtype=float), "Training Step (k)", True
    return np.arange(len(ordered), dtype=float), "Checkpoint Index", False


def _ckpt_label(r: dict) -> str:
    return f"{r['step'] / 1000:g}k" if r.get("step") is not None else r["name"][:14]


def _pick_checkpoint(finetuned: list[dict], key: str) -> dict:
    """Best checkpoint (for the metric `key`) among the fine-tuned ones."""
    vals = np.array([_metric_stat(r, key)[0] for r in finetuned], dtype=float)
    if not np.isfinite(vals).any():
        return finetuned[-1]
    return finetuned[int(np.nanargmax(vals) if _is_higher_better(key) else np.nanargmin(vals))]


def _save(fig, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- plots across checkpoints
def plot_run_metrics_across_checkpoints(
    results: list[dict],
    run_tag: str,
    dataset_name: str,
    split: str,
    out_dir: Path,
    baseline: dict | None = None,
) -> Path | None:
    """Main end-of-run plot: trend of ALL the statistics (MAE, RMSE, gripper accuracy, F1, ...) across the checkpoints."""
    ordered = sorted(results, key=_sort_key)
    if not ordered:
        return None
    keys = _plottable_keys(ordered[0].get("pooled", {}), ordered[0].get("episode_summary", {}))
    if not keys:
        return None

    _apply_thesis_style()
    n_cols = 3 if len(keys) > 4 else 2
    n_rows = int(np.ceil(len(keys) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.3 * n_cols, 3.6 * n_rows))
    axes_flat = np.atleast_1d(axes).ravel()
    x, x_label, has_steps = _x_axis(ordered)

    for ax, key in zip(axes_flat, keys):
        color = _group_color(key)
        higher_better = _is_higher_better(key)
        means, ci_lo, ci_hi = np.array([_metric_stat(r, key) for r in ordered], dtype=float).T
        pooled = np.array([r["pooled"].get(key, np.nan) for r in ordered], dtype=float)

        ax.plot(x, means, color=color, marker="o", markersize=4.8, linewidth=2.1, label="Episode Mean")
        ax.fill_between(x, ci_lo, ci_hi, color=color, alpha=0.15, label="95% Bootstrap CI")
        ax.plot(x, pooled, color="#111827", linestyle="--", marker="D", markersize=3.2,
                linewidth=1.1, alpha=0.75, label="Pooled (All Frames)")

        if baseline is not None:
            b_m, b_lo, b_hi = _metric_stat(baseline, key)
            if np.isfinite(b_m):
                ax.axhline(b_m, color="#DC2626", linestyle="-.", linewidth=1.8, label=f"Zero-shot OpenVLA ({b_m:.4f})")
                if np.isfinite(b_lo) and np.isfinite(b_hi):
                    ax.axhspan(b_lo, b_hi, color="#DC2626", alpha=0.08)

        valid = np.where(np.isfinite(means))[0]
        if len(valid) > 0:
            best = valid[int(np.argmax(means[valid]) if higher_better else np.argmin(means[valid]))]
            best_txt = f"{x[best]:.1f}k".replace(".0k", "k") if has_steps else f"#{best}"
            ax.scatter([x[best]], [means[best]], color="#F59E0B", edgecolors="#111827", marker="*", s=170,
                       zorder=5, label=f"Best: {best_txt} ({means[best]:.4f})")

        ax.set_title(f"{key} ({'↑' if higher_better else '↓'})")
        ax.set_xlabel(x_label)
        if not has_steps:
            ax.set_xticks(x)
            ax.set_xticklabels([r["name"][:16] for r in ordered], rotation=25, fontsize=7.5)
        ax.legend(loc="best", fontsize=7.8)

    for extra in axes_flat[len(keys):]:
        extra.set_visible(False)

    fig.suptitle(
        f"Offline Evaluation Across Training Checkpoints{' vs Zero-shot' if baseline else ''} — {run_tag}\n"
        f"Dataset: {dataset_name} ({split}) | {len(ordered)} checkpoints",
        fontsize=12, fontweight="bold", y=1.02,
    )
    return _save(fig, out_dir / f"run_metrics_{run_tag}_{dataset_name}_{split}.svg")


def plot_run_dof_progression(
    results: list[dict],
    run_tag: str,
    dataset_name: str,
    split: str,
    out_dir: Path,
    baseline: dict | None = None,
) -> Path | None:
    """Secondary end-of-run plot: evolution of the MAE and RMSE of each DoF (translation and rotation)."""
    ordered = sorted(results, key=_sort_key)
    if len(ordered) < 2 or not all("dof_mae" in r and "dof_rmse" in r for r in ordered):
        return None

    _apply_thesis_style()
    x, x_label, _ = _x_axis(ordered)
    has_base = baseline is not None and "dof_mae" in baseline and "dof_rmse" in baseline

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))
    for ax, field, marker, name in ((axes[0], "dof_mae", "o", "MAE"), (axes[1], "dof_rmse", "s", "RMSE")):
        values = np.array([r[field] for r in ordered], dtype=float)
        for i in range(6):
            ax.plot(x, values[:, i], marker=marker, markersize=4, linewidth=1.8, color=DOF_COLORS[i], label=DOF_LABELS[i])
            if has_base:
                ax.axhline(baseline[field][i], color=DOF_COLORS[i], linestyle=":", linewidth=1.5, alpha=0.8)
        if has_base:
            ax.plot([], [], color="#6B7280", linestyle=":", linewidth=1.5, label="Zero-shot (dotted)")
        ax.set_title(f"Per-DoF {name} Across Checkpoints (↓)")
        ax.set_xlabel(x_label)
        ax.set_ylabel(f"{name} (norm. action)")
        ax.legend(ncol=2, fontsize=8.2)

    fig.suptitle(f"Per-DoF Action Error Progression — {run_tag} | {dataset_name} ({split})",
                 fontsize=11.5, fontweight="bold", y=1.02)
    return _save(fig, out_dir / f"run_dof_{run_tag}_{dataset_name}_{split}.svg")


# --------------------------------------------------------------------------- zero-shot vs fine-tuned
COLOR_ZS, COLOR_BEST, COLOR_LAST = "#DC2626", "#059669", "#2563EB"


def print_comparison_table(baseline: dict, finetuned: list[dict]) -> None:
    last = finetuned[-1]
    print(f"\n{'metric':<34}{'zero-shot':>11}{'best FT':>11}{'(step)':>9}{'last FT':>11}{'Δ best':>10}")
    for k in _common_keys(baseline, finetuned):
        b = _metric_stat(baseline, k)[0]
        best = _pick_checkpoint(finetuned, k)
        bv = _metric_stat(best, k)[0]
        lv = _metric_stat(last, k)[0]
        delta = (bv - b) / abs(b) * 100 if np.isfinite(b) and b != 0 else float("nan")
        print(f"{k:<34}{b:>11.4f}{bv:>11.4f}{_ckpt_label(best):>9}{lv:>11.4f}{delta:>+9.1f}%")


def _plot_metric_bars(keys, baseline, finetuned, run_tag, dataset_name, split, out_dir) -> Path:
    """One panel per metric: Zero-shot | Best checkpoint | Last checkpoint, with 95% CI error bars."""
    last = finetuned[-1]
    n_cols = 3 if len(keys) > 4 else 2
    n_rows = int(np.ceil(len(keys) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.6 * n_cols, 3.5 * n_rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, key in zip(axes_flat, keys):
        best = _pick_checkpoint(finetuned, key)
        entries = [
            ("Zero-shot", baseline, COLOR_ZS),
            (f"Best\n({_ckpt_label(best)})", best, COLOR_BEST),
            (f"Last\n({_ckpt_label(last)})", last, COLOR_LAST),
        ]
        vals, errs = [], []
        for _, r, _ in entries:
            m, lo, hi = _metric_stat(r, key)
            vals.append(m)
            errs.append([max(m - lo, 0.0), max(hi - m, 0.0)] if np.isfinite(lo) and np.isfinite(hi) else [0.0, 0.0])

        x = np.arange(3)
        ax.bar(x, vals, color=[c for _, _, c in entries], alpha=0.88, edgecolor="#1F2937",
               yerr=np.array(errs, dtype=float).T, capsize=4, error_kw={"elinewidth": 1.2, "ecolor": "#111827"})
        ax.set_xticks(x)
        ax.set_xticklabels([lab for lab, _, _ in entries], fontsize=8.5)
        for xi, v in zip(x, vals):
            if np.isfinite(v):
                ax.annotate(f"{v:.3f}", (xi, v), ha="center", va="bottom", fontsize=7.8,
                            xytext=(0, 3), textcoords="offset points")
        if np.isfinite(vals[0]) and np.isfinite(vals[1]) and vals[0] != 0:
            ax.text(0.98, 0.97, f"best vs zero-shot: {(vals[1] - vals[0]) / abs(vals[0]) * 100:+.1f}%",
                    transform=ax.transAxes, ha="right", va="top", fontsize=8, color="#111827",
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#9CA3AF", alpha=0.9))
        ax.set_title(f"{key} ({'↑' if _is_higher_better(key) else '↓'})")

    for extra in axes_flat[len(keys):]:
        extra.set_visible(False)
    fig.suptitle(f"Zero-shot OpenVLA vs Fine-tuned — {run_tag}\n"
                 f"Dataset: {dataset_name} ({split}) | error bars = 95% bootstrap CI",
                 fontsize=12, fontweight="bold", y=1.03)
    return _save(fig, out_dir / f"zero_shot_vs_finetuned_{run_tag}_{dataset_name}_{split}.svg")


def _plot_dof_bars(baseline, finetuned, run_tag, dataset_name, split, out_dir) -> Path:
    """Per-DoF MAE / RMSE: zero-shot vs best vs last checkpoint."""
    last = finetuned[-1]
    best = min(finetuned, key=lambda r: float(np.mean(r["dof_mae"])))
    x, w = np.arange(6), 0.26

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))
    for ax, field, name in ((axes[0], "dof_mae", "MAE"), (axes[1], "dof_rmse", "RMSE")):
        for offset, r, color, label in (
            (-w, baseline, COLOR_ZS, "Zero-shot"),
            (0, best, COLOR_BEST, f"Best FT ({_ckpt_label(best)})"),
            (w, last, COLOR_LAST, f"Last FT ({_ckpt_label(last)})"),
        ):
            ax.bar(x + offset, r[field], w, color=color, alpha=0.88, edgecolor="#1F2937", label=label)
        ax.set_xticks(x)
        ax.set_xticklabels(DOF_LABELS)
        ax.set_ylabel(f"{name} (norm. action)")
        ax.set_title(f"Per-DoF {name}: Zero-shot vs Fine-tuned (↓)")
        ax.legend(fontsize=8.2)

    fig.suptitle(f"Per-DoF Action Error — {run_tag} | {dataset_name} ({split})",
                 fontsize=11.5, fontweight="bold", y=1.02)
    return _save(fig, out_dir / f"zero_shot_vs_finetuned_dof_{run_tag}_{dataset_name}_{split}.svg")


def plot_zero_shot_vs_finetuned(
    baseline: dict,
    finetuned: list[dict],
    run_tag: str,
    dataset_name: str,
    split: str,
    out_dir: Path,
) -> tuple[Path | None, Path | None]:
    """Direct comparison between zero-shot OpenVLA and the fine-tuned checkpoints (aggregate metrics + per-DoF)."""
    if not finetuned:
        return None, None
    _apply_thesis_style()

    keys = _common_keys(baseline, finetuned)
    out_metrics = _plot_metric_bars(keys, baseline, finetuned, run_tag, dataset_name, split, out_dir) if keys else None
    has_dof = "dof_mae" in baseline and all("dof_mae" in r for r in finetuned)
    out_dof = _plot_dof_bars(baseline, finetuned, run_tag, dataset_name, split, out_dir) if has_dof else None
    return out_metrics, out_dof


def plot_single_checkpoint_summary(
    metrics: dict,
    summary: dict,
    model_name: str,
    dataset_name: str,
    split: str,
    out_dir: Path,
) -> None:
    """Optional dashboard of a single checkpoint (--per_model_plots)."""
    flat = flatten(metrics)
    keys = _plottable_keys(flat, summary)
    if not keys:
        return
    _apply_thesis_style()
    fig, ax = plt.subplots(figsize=(8.2, max(3.6, 0.42 * len(keys))))
    y = np.arange(len(keys))
    vals = [summary[k]["mean"] if k in summary else flat.get(k, np.nan) for k in keys]
    ax.barh(y, vals, color=[_group_color(k) for k in keys], alpha=0.85, edgecolor="#1F2937")
    ax.set_yticks(y)
    ax.set_yticklabels(keys)
    ax.invert_yaxis()
    ax.set_title(f"{model_name}\n{dataset_name} ({split})")
    _save(fig, out_dir / f"summary_{split}.svg")


# --------------------------------------------------------------------------- main
def parse_args():
    ap = argparse.ArgumentParser(
        description="Automatically evaluates ALL the checkpoints of a training run and plots the final statistics."
    )
    ap.add_argument("--run", "--run_filter", dest="run", type=str, default=None,
                    help="Name (or substring) of the training run whose checkpoints are evaluated")
    ap.add_argument("--dataset", type=str, default=None,
                    help="Substring of the dataset name (e.g. 'v9.0_base'): skips the interactive prompt, "
                         "useful to launch several evaluations in parallel")
    ap.add_argument("--split", type=str, default="val", choices=["val", "train", "test"])
    ap.add_argument("--stride", type=int, default=1,
                    help="Sample 1 frame every N timesteps (e.g. --stride 2 or 3 = 2x/3x faster, keeping all the episodes)")
    ap.add_argument("--max_demos", type=int, default=None, help="Optionally limits the number of episodes")
    ap.add_argument("--num_gpus", type=int, default=None,
                    help="Number of GPUs used in parallel over the checkpoints (default: all the visible GPUs)")
    ap.add_argument("--zero_shot", action=argparse.BooleanOptionalAction, default=True,
                    help="Also evaluates the base OpenVLA (no adapter) as a baseline and produces the comparison plots")
    ap.add_argument("--zero_shot_unnorm_key", type=str, default=None,
                    help="ADVANCED: unnorm_key different from settings.unnorm_key for the baseline. Usually NOT needed: "
                         "the statistics of your dataset are registered on the base model automatically")
    ap.add_argument("--dataset_stats", type=Path, default=None,
                    help="Path of the dataset_statistics.json of your dataset (default: searched automatically in the "
                         "checkpoints of the run). Used to de-normalize the base model with YOUR statistics")
    ap.add_argument("--adapters_dir", type=Path, default=Path(settings.adapters_root))
    ap.add_argument("--skip_done", action=argparse.BooleanOptionalAction, default=True,
                    help="Reuses the JSONs of the checkpoints already evaluated on this dataset/split/stride")
    ap.add_argument("--per_model_plots", action=argparse.BooleanOptionalAction, default=False,
                    help="Also saves an individual plot inside the folder of each checkpoint")
    return ap.parse_args()


def main():
    args = parse_args()
    thesis_root = Path(__file__).parent.resolve().parents[1]
    evals_root = thesis_root / "evaluations"
    stride = max(1, args.stride)

    dataset_dir, eval_file = select_dataset(thesis_root / "hdf5_data", args.split, args.dataset)

    # 1) Select the training run -> takes ALL its N checkpoints ordered by step
    run_tag, models = select_run_checkpoints(args.adapters_dir, args.run)
    print("=" * 68)
    print(f"Selected training run: {run_tag} ({len(models)} checkpoints)")
    for i, m in enumerate(models):
        print(f"  [{i:02d}] step={str(m['step']):<7} {m['name']}")
    print("=" * 68)

    # 1b) Zero-shot baseline (base OpenVLA): evaluated together with the checkpoints, with the same pipeline/cache.
    eval_models = list(models)
    if args.zero_shot:
        zero_shot = make_zero_shot_entry(run_tag, models, args)
        eval_models.insert(0, zero_shot)
        print(f"[Zero-shot] dataset_statistics.json: {zero_shot['stats_path'] or 'NOT FOUND'}")

    # 2) Reload the models already evaluated with the same configuration.
    results, pending = [], []
    for m in eval_models:
        cached = load_cached_result(m, evals_root, dataset_dir.name, args.split, stride, args.max_demos) if args.skip_done else None
        if cached is not None:
            results.append(cached)
        else:
            pending.append(m)
    if results:
        print(f"[Cache] Reloaded {len(results)}/{len(eval_models)} already evaluated models.")

    # 3) Evaluate the missing models (the dataset is loaded and preprocessed only once).
    if pending:
        cached_data = load_preprocessed_dataset(eval_file, max_demos=args.max_demos, stride=stride)
        print(f"Frames ready in RAM: {len(cached_data['images'])} (stride={cached_data['stride']})")

        avail_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        n_workers = min(len(pending), args.num_gpus or max(1, avail_gpus))
        common = (dataset_dir.name, args.split, str(thesis_root), args.per_model_plots)

        if n_workers > 1 and avail_gpus >= n_workers:
            print(f"[Parallel] Distributing {len(pending)} checkpoints over {n_workers} GPUs...")
            shards = [pending[g::n_workers] for g in range(n_workers)]
            with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn")) as pool:
                futures = [pool.submit(_eval_checkpoint_shard, g, shards[g], cached_data, *common)
                           for g in range(n_workers)]
                for fut in futures:
                    results.extend(fut.result())
        else:
            results.extend(_eval_checkpoint_shard(None, pending, cached_data, *common))

    # Split the zero-shot baseline from the fine-tuned checkpoints (ordered by increasing step).
    baseline = next((r for r in results if r.get("zero_shot")), None)
    results = sorted((r for r in results if not r.get("zero_shot")), key=_sort_key)

    # 4) Save the run summary JSON + the FINAL PLOTS of all the statistics across the N checkpoints.
    evals_root.mkdir(parents=True, exist_ok=True)
    summary_json = evals_root / f"run_summary_{run_tag}_{dataset_dir.name}_{args.split}.json"
    summary_json.write_text(
        json.dumps(
            {
                "run": run_tag,
                "dataset": dataset_dir.name,
                "split": args.split,
                "stride": stride,
                "n_checkpoints": len(results),
                "zero_shot": baseline,
                "checkpoints": results,
            },
            indent=4,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    plot_args = (run_tag, dataset_dir.name, args.split, evals_root)
    outputs = [
        ("Statistics plot (MAE, RMSE, gripper, ...)", plot_run_metrics_across_checkpoints(results, *plot_args, baseline)),
        ("Per-DoF errors across steps", plot_run_dof_progression(results, *plot_args, baseline)),
    ]
    if baseline is not None and results:
        print_comparison_table(baseline, results)
        plot_cmp, plot_cmp_dof = plot_zero_shot_vs_finetuned(baseline, results, *plot_args)
        outputs += [("Zero-shot vs fine-tuned (metrics)", plot_cmp), ("Zero-shot vs fine-tuned (per-DoF)", plot_cmp_dof)]

    print("\n" + "=" * 68)
    print(f"Evaluation completed for {len(results)} checkpoints of the run '{run_tag}'.")
    print(f"Summary JSON: {summary_json}")
    for label, path in outputs:
        if path:
            print(f"{label}: {path}")
    print("=" * 68)


if __name__ == "__main__":
    main()