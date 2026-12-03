import os
os.environ["USE_TF"] = "0"  # Disabilita i warning di TensorFlow

import argparse
import contextlib
import hashlib
from concurrent.futures import ProcessPoolExecutor
import io
import json
import multiprocessing as mp
import re
import time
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


ZERO_SHOT_NAME = "openvla_zero_shot"  # cartella in evaluations/ dove viene salvata/cachata la baseline


# --------------------------------------------------------------------------- preprocessing & RAM cache
def prepare_frame(image: np.ndarray, jpeg: bool = True, out_size: int = 224, area_scale: float = 0.9) -> np.ndarray:
    """
    Stesso preprocessing della valutazione ONLINE (evaluate_model.prepare_rgb):
    JPEG round-trip + center crop al 90% dell'area.
    """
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
    Carica e preprocessa i frame UNA SOLA VOLTA in RAM prima del loop sugli N checkpoint,
    evitando di ripetere I/O HDF5, encoding JPEG e resize PIL per ogni singolo checkpoint.
    """
    stride = max(1, int(stride))
    images: list[np.ndarray] = []
    instructions: list[str] = []
    gt_actions: list[np.ndarray] = []
    demo_names: list[str] = []

    with h5py.File(hdf5_path, "r") as f:
        demos = sorted(f["data"].keys())
        if max_demos is not None:
            demos = demos[:max_demos]

        for demo_name in tqdm(demos, desc="Preprocessing dataset (1x)", leave=False):
            grp = f["data"][demo_name]
            actions = np.asarray(grp["actions_openvla"], dtype=np.float32)
            rgb_ds = grp["obs"]["agentview_rgb"]
            instruction = grp.attrs["language_instruction"]
            if isinstance(instruction, bytes):
                instruction = instruction.decode("utf-8")

            for t in range(0, len(actions), stride):
                images.append(prepare_frame(rgb_ds[t]))
                instructions.append(instruction)
                gt_actions.append(actions[t])
                demo_names.append(demo_name)

    return {
        "images": images,
        "instructions": instructions,
        "gt_actions": np.stack(gt_actions, axis=0).astype(np.float32) if gt_actions else np.empty((0, 7), dtype=np.float32),
        "demo_names": demo_names,
        "stride": stride,
        "max_demos": max_demos,
    }


# --------------------------------------------------------------------------- run & checkpoint discovery
def _extract_step(name: str) -> int | None:
    m_step = re.search(r"(?:chkpt|step)[_-]?(\d+)", name)
    return int(m_step.group(1)) if m_step else None


def _extract_run_tag(name: str) -> str:
    m_note = re.search(r"--([^-]+(?:-[^-]+)*)--image_aug", name)
    if m_note:
        return m_note.group(1)
    cleaned = re.sub(r"[_-]?(?:chkpt|step)[_-]?\d+$", "", name)
    return cleaned or name


def discover_training_runs(adapters_dir: Path) -> dict[str, list[dict]]:
    """Raggruppa tutti i checkpoint validi in `adapters_dir` per training run, ordinati per step crescente."""
    runs: dict[str, list[dict]] = {}
    for p in adapters_dir.iterdir():
        if not p.is_dir() or not (p / "adapter_config.json").is_file():
            continue
        run_tag = _extract_run_tag(p.name)
        runs.setdefault(run_tag, []).append({
            "run": run_tag,
            "name": p.name,
            "path": p.resolve(),
            "step": _extract_step(p.name),
            "mtime": p.stat().st_mtime,
        })

    for run_tag in runs:
        runs[run_tag].sort(key=lambda m: (m["step"] is None, m["step"] if m["step"] is not None else 0, m["name"]))

    return dict(sorted(runs.items(), key=lambda kv: max(m["mtime"] for m in kv[1]), reverse=True))


def select_run_checkpoints(adapters_dir: Path, run_query: str | None) -> tuple[str, list[dict]]:
    """Seleziona una training run (da CLI `--run` o da menu interattivo) e restituisce tutti i suoi checkpoint."""
    runs = discover_training_runs(adapters_dir)
    if not runs:
        raise RuntimeError(f"Nessun checkpoint valido trovato in: {adapters_dir}")

    if run_query:
        if run_query in runs:
            return run_query, runs[run_query]
        matched_tags = [tag for tag in runs if run_query in tag]
        if len(matched_tags) == 1:
            tag = matched_tags[0]
            return tag, runs[tag]
        if len(matched_tags) > 1:
            runs = {tag: runs[tag] for tag in matched_tags}
        else:
            # --run puo' essere anche il percorso/nome completo della cartella di un checkpoint:
            # in quel caso usa il tag piu' lungo contenuto nel nome (es. '...--v9.0_xxx--image_aug--chkpt5000')
            q_name = Path(run_query).name
            contained = [tag for tag in runs if tag in q_name]
            if contained:
                tag = max(contained, key=len)
                return tag, runs[tag]
            raise ValueError(f"Nessuna training run corrisponde a '{run_query}'. Disponibili: {list(runs.keys())}")

    run_list = list(runs.items())
    print("=" * 68)
    print("Available training runs:")
    for i, (tag, ckpts) in enumerate(run_list):
        steps = [c["step"] for c in ckpts if c["step"] is not None]
        span = f"{steps[0] // 1000}k -> {steps[-1] // 1000}k" if len(steps) >= 2 else (f"{steps[0]} step" if steps else "no step")
        print(f"[{i}] {tag}  ({len(ckpts)} checkpoints: {span})")

    choice = input("\nChosen training run index (Enter => Latest): ").strip()
    idx = int(choice) if choice else 0
    if not 0 <= idx < len(run_list):
        raise ValueError("Invalid training run index!")
    return run_list[idx]


# --------------------------------------------------------------------------- statistics
def flatten(d: dict, prefix: str = "") -> dict:
    """{'arm': {'mae': 0.1}} -> {'arm.mae': 0.1}. Tiene solo le foglie scalari."""
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        elif isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
            out[key] = float(v)
    return out


def bootstrap_ci(x: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """IC 95% della media ricampionando gli episodi con reinserimento."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def summarize(rows: dict) -> dict:
    """rows: {episodio: {metrica: valore}} -> {metrica: {mean, std, ci95, n}}."""
    out = {}
    for k in sorted({k for r in rows.values() for k in r}):
        x = np.array([r[k] for r in rows.values() if k in r and np.isfinite(r[k])], dtype=float)
        if len(x) == 0:
            continue
        lo, hi = bootstrap_ci(x)
        out[k] = {
            "mean": float(x.mean()),
            "std": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
            "ci95": [lo, hi],
            "n": int(len(x)),
        }
    return out


def per_episode_metrics(gt: np.ndarray, pred: np.ndarray, demos: list[str]) -> dict:
    demos_arr = np.asarray(demos)
    rows = {}
    for d in dict.fromkeys(demos):
        m = demos_arr == d
        try:
            rows[d] = flatten(compute_metrics(gt[m], pred[m]))
        except Exception as e:
            print(f"  [!] Metriche non calcolabili per {d}: {e}")
    return rows


# --------------------------------------------------------------------------- zero-shot (base model, no adapter)
def _zero_shot_context(host, adapter_loaded: bool):
    """
    Restituisce un context manager dentro cui SwappableVLA si comporta come OpenVLA base (nessun adapter LoRA).

    Ordine di tentativi:
      1) un metodo nativo di `host` (`disable_adapter()` / `zero_shot()`) che sia un context manager;
      2) `disable_adapter()` di PEFT sul modello wrappato (host.model / host.vla / host.peft_model / host.policy);
      3) se nessun adapter e' ancora stato caricato in questo processo, il modello e' gia' quello base.
    Altrimenti solleva un errore esplicito (in tal caso va esposto un metodo equivalente in SwappableVLA).
    """
    for attr in ("disable_adapter", "zero_shot"):
        fn = getattr(host, attr, None)
        if callable(fn):
            cm = fn()
            if hasattr(cm, "__enter__"):
                return cm
    for attr in ("model", "vla", "peft_model", "policy"):
        fn = getattr(getattr(host, attr, None), "disable_adapter", None)
        if callable(fn):
            return fn()
    if not adapter_loaded:
        return contextlib.nullcontext()
    raise RuntimeError(
        "Impossibile ottenere il modello base da SwappableVLA dopo aver caricato un adapter. "
        "Aggiungi in scripts/evaluations/vla_runtime.py un context manager `disable_adapter()` "
        "(es. `return self.model.disable_adapter()` se il modello e' un PeftModel)."
    )


def find_dataset_statistics(models: list[dict]) -> Path | None:
    """
    Cerca `dataset_statistics.json` (le norm_stats del TUO dataset salvate dal fine-tuning) dentro i checkpoint
    della run (o nella loro cartella padre), partendo dall'ultimo checkpoint.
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
    """Possibili oggetti modello dentro SwappableVLA (compreso l'unwrap di PEFT) che possono avere `norm_stats`."""
    cands, seen = [], set()

    def add(o):
        if o is not None and id(o) not in seen:
            seen.add(id(o))
            cands.append(o)

    for attr in ("model", "vla", "peft_model", "policy", "base_model"):
        o = getattr(host, attr, None)
        add(o)
        if o is not None:
            gb = getattr(o, "get_base_model", None)
            if callable(gb):
                try:
                    add(gb())
                except Exception:
                    pass
            add(getattr(o, "base_model", None))
            add(getattr(getattr(o, "base_model", None), "model", None))
    add(host)
    return cands


def ensure_norm_stats(host, unnorm_key: str, stats_path: str | None, tag: str = "") -> None:
    """
    Garantisce che il modello BASE conosca `unnorm_key`: se manca, registra le statistiche del dataset custom
    (lette da dataset_statistics.json) in `norm_stats`, esattamente come hanno i checkpoint fine-tunati.
    In questo modo lo zero-shot viene de-normalizzato con le STESSE statistiche dei modelli fine-tunati.
    """
    holders = [o for o in _candidate_models(host) if isinstance(getattr(o, "norm_stats", None), dict)]
    if holders and all(unnorm_key in o.norm_stats for o in holders):
        return  # gia' presente (ad es. perche' SwappableVLA la inietta da solo)

    if not stats_path:
        raise RuntimeError(
            f"{tag}unnorm_key '{unnorm_key}' assente nel modello base e nessun dataset_statistics.json trovato "
            f"nei checkpoint. Passa --dataset_stats /percorso/dataset_statistics.json"
        )
    with open(stats_path, encoding="utf-8") as f:
        stats = json.load(f)
    if unnorm_key not in stats:
        raise RuntimeError(f"{tag}'{unnorm_key}' non e' in {stats_path} (chiavi disponibili: {list(stats)})")
    if not holders:
        raise RuntimeError(
            f"{tag}Non trovo `norm_stats` dentro SwappableVLA: espone l'attributo (es. `self.model.norm_stats`) "
            f"o registra manualmente le statistiche prima dello zero-shot."
        )
    for o in holders:
        o.norm_stats.update(stats)
    print(f"{tag}[Zero-shot] norm_stats del dataset '{unnorm_key}' registrate sul modello base da {stats_path}")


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
    Carica una sola volta SwappableVLA sulla GPU assegnata, valuta tutti i checkpoint dello shard
    in sequential adapter-swap e calcola tutte le statistiche per ciascun checkpoint.
    """
    if gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    thesis_root = Path(thesis_root_str)
    images = cached_data["images"]
    instructions = cached_data["instructions"]
    all_gt = cached_data["gt_actions"]
    all_demos = cached_data["demo_names"]
    stride = cached_data["stride"]
    max_demos = cached_data["max_demos"]

    host = SwappableVLA(settings.openvla_path)
    tag_prefix = f"[GPU {gpu_id}] " if gpu_id is not None else ""
    shard_results = []

    adapter_loaded = False
    # la baseline zero-shot va valutata per prima nello shard (prima di qualunque swap)
    shard_models = sorted(shard_models, key=lambda m: not m.get("zero_shot", False))

    for m in shard_models:
        is_zs = bool(m.get("zero_shot", False))
        step_lbl = "ZERO-SHOT" if is_zs else (f"step {m['step']}" if m["step"] is not None else m["name"])
        print(f"{tag_prefix}Valutazione {step_lbl} ({m['name']})...")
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
            preds_list = [
                host.predict_single_official(im, ins, unnorm_key)
                for im, ins in tqdm(
                    zip(images, instructions),
                    total=len(images),
                    desc=f"{tag_prefix}{step_lbl}",
                    leave=False,
                )
            ]
        all_pred = np.stack(preds_list, axis=0).astype(np.float32)
        elapsed = time.time() - t0
        fps = len(images) / max(elapsed, 1e-6)

        metrics = compute_metrics(all_gt, all_pred)
        pooled_flat = flatten(metrics)

        results_dir = thesis_root / "evaluations" / m["name"]
        save_metrics(m["name"], dataset_name, split, metrics, results_dir)

        rows = per_episode_metrics(all_gt, all_pred, all_demos)
        summary = summarize(rows)
        dof_mae = np.abs(all_pred[:, :6] - all_gt[:, :6]).mean(axis=0).tolist()
        dof_rmse = np.sqrt(np.mean((all_pred[:, :6] - all_gt[:, :6]) ** 2, axis=0)).tolist()

        results_dir.mkdir(parents=True, exist_ok=True)
        # il nome include il dataset: valutare lo stesso checkpoint su dataset diversi NON sovrascrive i risultati
        with open(results_dir / f"offline_per_episode_{dataset_name}_{split}.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "dataset": dataset_name,
                    "split": split,
                    "stride": stride,
                    "max_demos": max_demos,
                    "pooled": pooled_flat,
                    "per_episode": rows,
                    "summary": summary,
                    "dof_mae": dof_mae,
                    "dof_rmse": dof_rmse,
                },
                f,
                indent=4,
                ensure_ascii=False,
            )

        if per_model_plots:
            plots_dir = results_dir / f"plots_{dataset_name}_{split}"
            plots_dir.mkdir(parents=True, exist_ok=True)
            plot_single_checkpoint_summary(metrics, summary, m["name"], dataset_name, split, plots_dir)

        print(f"{tag_prefix}Completato {step_lbl} in {elapsed:.1f}s ({fps:.1f} FPS)")
        shard_results.append({
            "run": m["run"],
            "name": m["name"],
            "path": str(m["path"]) if m["path"] is not None else None,
            "step": m["step"],
            "zero_shot": is_zs,
            "pooled": pooled_flat,
            "episode_summary": summary,
            "dof_mae": dof_mae,
            "dof_rmse": dof_rmse,
        })

    del host
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return shard_results


# --------------------------------------------------------------------------- plotting across checkpoints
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


def _filter_plottable_scalar_keys(flat_metrics: dict, summary: dict) -> list[str]:
    excluded = {"num_frames", "num_episodes", "n_frames", "n_episodes"}
    keys = list(dict.fromkeys([*flat_metrics.keys(), *summary.keys()]))
    return [k for k in keys if k.split(".")[-1] not in excluded]


def _group_color(key: str) -> str:
    prefix = key.split(".")[0].lower()
    palette = {
        "arm": "#2563EB",
        "translation": "#2563EB",
        "rotation": "#7C3AED",
        "gripper": "#059669",
        "overall": "#D97706",
        "action": "#0891B2",
    }
    return palette.get(prefix, "#4F46E5")


def _is_higher_better(key: str) -> bool:
    k_low = key.lower()
    return any(tok in k_low for tok in ("acc", "f1", "prec", "rec", "r2", "score", "success"))


def _metric_stat(r: dict, key: str) -> tuple[float, float, float]:
    """(media per-episodio, ci_lo, ci_hi) di una metrica; se non c'e' il summary usa il valore pooled."""
    ep_s = r.get("episode_summary", {})
    if key in ep_s:
        return ep_s[key]["mean"], ep_s[key]["ci95"][0], ep_s[key]["ci95"][1]
    v = r.get("pooled", {}).get(key, np.nan)
    return v, v, v


def plot_run_metrics_across_checkpoints(
    results: list[dict],
    run_tag: str,
    dataset_name: str,
    split: str,
    out_dir: Path,
    baseline: dict | None = None,
) -> Path | None:
    """
    Grafico principale di fine run: plotta l'andamento di TUTTE le statistiche (MAE, RMSE,
    Gripper Accuracy, F1, ecc.) lungo gli N checkpoint della training run.
    """
    ordered = sorted(results, key=lambda r: (r["step"] is None, r["step"] if r["step"] is not None else 0, r["name"]))
    if not ordered:
        return None

    all_keys = _filter_plottable_scalar_keys(ordered[0].get("pooled", {}), ordered[0].get("episode_summary", {}))
    if not all_keys:
        return None

    _apply_thesis_style()
    n_cols = 3 if len(all_keys) > 4 else 2
    n_rows = int(np.ceil(len(all_keys) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.3 * n_cols, 3.6 * n_rows))
    axes_flat = np.atleast_1d(axes).ravel()

    has_steps = all(r["step"] is not None for r in ordered)
    x_vals = np.array([r["step"] / 1000.0 for r in ordered], dtype=float) if has_steps else np.arange(len(ordered), dtype=float)
    x_label = "Training Step (k)" if has_steps else "Checkpoint Index"

    for idx, key in enumerate(all_keys):
        ax = axes_flat[idx]
        color = _group_color(key)
        higher_better = _is_higher_better(key)

        means, ci_los, ci_his, pooleds = [], [], [], []
        for r in ordered:
            ep_s = r.get("episode_summary", {})
            p_v = r["pooled"].get(key, np.nan)
            if key in ep_s:
                m_v = ep_s[key]["mean"]
                lo, hi = ep_s[key]["ci95"]
            else:
                m_v, lo, hi = p_v, p_v, p_v
            means.append(m_v)
            ci_los.append(lo)
            ci_his.append(hi)
            pooleds.append(p_v)

        means_arr = np.array(means, dtype=float)
        ci_los_arr = np.array(ci_los, dtype=float)
        ci_his_arr = np.array(ci_his, dtype=float)
        pooled_arr = np.array(pooleds, dtype=float)

        ax.plot(x_vals, means_arr, color=color, marker="o", markersize=4.8, linewidth=2.1, label="Episode Mean")
        ax.fill_between(x_vals, ci_los_arr, ci_his_arr, color=color, alpha=0.15, label="95% Bootstrap CI")
        ax.plot(x_vals, pooled_arr, color="#111827", linestyle="--", marker="D", markersize=3.2,
                linewidth=1.1, alpha=0.75, label="Pooled (All Frames)")

        if baseline is not None:
            b_m, b_lo, b_hi = _metric_stat(baseline, key)
            if np.isfinite(b_m):
                ax.axhline(b_m, color="#DC2626", linestyle="-.", linewidth=1.8, label=f"Zero-shot OpenVLA ({b_m:.4f})")
                if np.isfinite(b_lo) and np.isfinite(b_hi):
                    ax.axhspan(b_lo, b_hi, color="#DC2626", alpha=0.08)

        valid = np.where(np.isfinite(means_arr))[0]
        if len(valid) > 0:
            best_i = valid[int(np.argmax(means_arr[valid]) if higher_better else np.argmin(means_arr[valid]))]
            best_step_txt = f"{x_vals[best_i]:.1f}k".replace(".0k", "k") if has_steps else f"#{best_i}"
            ax.scatter(
                [x_vals[best_i]],
                [means_arr[best_i]],
                color="#F59E0B",
                edgecolors="#111827",
                marker="*",
                s=170,
                zorder=5,
                label=f"Best: {best_step_txt} ({means_arr[best_i]:.4f})",
            )

        direction = "↑" if higher_better else "↓"
        ax.set_title(f"{key} ({direction})")
        ax.set_xlabel(x_label)
        if not has_steps:
            ax.set_xticks(x_vals)
            ax.set_xticklabels([r["name"][:16] for r in ordered], rotation=25, fontsize=7.5)
        ax.legend(loc="best", fontsize=7.8)

    for extra_ax in axes_flat[len(all_keys):]:
        extra_ax.set_visible(False)

    fig.suptitle(
        f"Offline Evaluation Across Training Checkpoints{' vs Zero-shot' if baseline else ''} — {run_tag}\n"
        f"Dataset: {dataset_name} ({split}) | {len(ordered)} checkpoints",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path = out_dir / f"run_metrics_{run_tag}_{dataset_name}_{split}.svg"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_run_dof_progression(
    results: list[dict],
    run_tag: str,
    dataset_name: str,
    split: str,
    out_dir: Path,
    baseline: dict | None = None,
) -> Path | None:
    """Grafico secondario di fine run: evoluzione di MAE e RMSE sui singoli DoF (traslazione e rotazione)."""
    ordered = sorted(results, key=lambda r: (r["step"] is None, r["step"] if r["step"] is not None else 0, r["name"]))
    if len(ordered) < 2 or not all("dof_mae" in r and "dof_rmse" in r for r in ordered):
        return None

    _apply_thesis_style()
    has_steps = all(r["step"] is not None for r in ordered)
    x_vals = np.array([r["step"] / 1000.0 for r in ordered], dtype=float) if has_steps else np.arange(len(ordered), dtype=float)
    x_label = "Training Step (k)" if has_steps else "Checkpoint Index"

    dof_maes = np.array([r["dof_mae"] for r in ordered], dtype=float)
    dof_rmses = np.array([r["dof_rmse"] for r in ordered], dtype=float)
    labels = [r"$\Delta x$", r"$\Delta y$", r"$\Delta z$", r"$\Delta r_x$", r"$\Delta r_y$", r"$\Delta r_z$"]
    colors = ["#2563EB", "#0891B2", "#059669", "#7C3AED", "#D97706", "#DC2626"]

    fig, (ax_mae, ax_rmse) = plt.subplots(1, 2, figsize=(12.2, 4.4))
    for d_idx in range(6):
        ax_mae.plot(x_vals, dof_maes[:, d_idx], marker="o", markersize=4, linewidth=1.8, color=colors[d_idx], label=labels[d_idx])
        ax_rmse.plot(x_vals, dof_rmses[:, d_idx], marker="s", markersize=4, linewidth=1.8, color=colors[d_idx], label=labels[d_idx])

    if baseline is not None and "dof_mae" in baseline and "dof_rmse" in baseline:
        for d_idx in range(6):
            ax_mae.axhline(baseline["dof_mae"][d_idx], color=colors[d_idx], linestyle=":", linewidth=1.5, alpha=0.8)
            ax_rmse.axhline(baseline["dof_rmse"][d_idx], color=colors[d_idx], linestyle=":", linewidth=1.5, alpha=0.8)
        for ax in (ax_mae, ax_rmse):
            ax.plot([], [], color="#6B7280", linestyle=":", linewidth=1.5, label="Zero-shot (dotted)")

    ax_mae.set_title("Per-DoF MAE Across Checkpoints (↓)")
    ax_mae.set_xlabel(x_label)
    ax_mae.set_ylabel("MAE (norm. action)")
    ax_mae.legend(ncol=2, fontsize=8.2)

    ax_rmse.set_title("Per-DoF RMSE Across Checkpoints (↓)")
    ax_rmse.set_xlabel(x_label)
    ax_rmse.set_ylabel("RMSE (norm. action)")
    ax_rmse.legend(ncol=2, fontsize=8.2)

    fig.suptitle(
        f"Per-DoF Action Error Progression — {run_tag} | {dataset_name} ({split})",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path = out_dir / f"run_dof_{run_tag}_{dataset_name}_{split}.svg"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def _pick_checkpoint(finetuned: list[dict], key: str) -> dict:
    """Miglior checkpoint (per la metrica `key`) tra quelli fine-tunati."""
    higher_better = _is_higher_better(key)
    vals = np.array([_metric_stat(r, key)[0] for r in finetuned], dtype=float)
    if not np.isfinite(vals).any():
        return finetuned[-1]
    idx = int(np.nanargmax(vals) if higher_better else np.nanargmin(vals))
    return finetuned[idx]


def _ckpt_label(r: dict) -> str:
    return f"{r['step'] / 1000:g}k" if r.get("step") is not None else r["name"][:14]


def print_comparison_table(baseline: dict, finetuned: list[dict]) -> None:
    keys = [k for k in _filter_plottable_scalar_keys(baseline.get("pooled", {}), baseline.get("episode_summary", {}))
            if k in finetuned[0].get("pooled", {})]
    last = finetuned[-1]
    print(f"\n{'metric':<34}{'zero-shot':>11}{'best FT':>11}{'(step)':>9}{'last FT':>11}{'Δ best':>10}")
    for k in keys:
        b = _metric_stat(baseline, k)[0]
        best = _pick_checkpoint(finetuned, k)
        bv = _metric_stat(best, k)[0]
        lv = _metric_stat(last, k)[0]
        delta = (bv - b) / abs(b) * 100 if np.isfinite(b) and b != 0 else float("nan")
        print(f"{k:<34}{b:>11.4f}{bv:>11.4f}{_ckpt_label(best):>9}{lv:>11.4f}{delta:>+9.1f}%")


def plot_zero_shot_vs_finetuned(
    baseline: dict,
    finetuned: list[dict],
    run_tag: str,
    dataset_name: str,
    split: str,
    out_dir: Path,
) -> tuple[Path | None, Path | None]:
    """
    Confronto diretto OpenVLA zero-shot vs fine-tuned:
      - grafico 1: per ogni metrica 3 barre (Zero-shot | Miglior checkpoint | Ultimo checkpoint) con IC95%
        e variazione percentuale del migliore rispetto alla baseline;
      - grafico 2: MAE / RMSE per singolo DoF (zero-shot vs migliore vs ultimo).
    """
    if not finetuned:
        return None, None
    _apply_thesis_style()
    c_zs, c_best, c_last = "#DC2626", "#059669", "#2563EB"
    last = finetuned[-1]

    # ---- 1) metriche aggregate
    keys = [k for k in _filter_plottable_scalar_keys(baseline.get("pooled", {}), baseline.get("episode_summary", {}))
            if k in finetuned[0].get("pooled", {})]
    out_metrics = None
    if keys:
        n_cols = 3 if len(keys) > 4 else 2
        n_rows = int(np.ceil(len(keys) / n_cols))
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.6 * n_cols, 3.5 * n_rows))
        axes_flat = np.atleast_1d(axes).ravel()
        for ax, key in zip(axes_flat, keys):
            best = _pick_checkpoint(finetuned, key)
            entries = [
                ("Zero-shot", baseline, c_zs),
                (f"Best\n({_ckpt_label(best)})", best, c_best),
                (f"Last\n({_ckpt_label(last)})", last, c_last),
            ]
            vals, errs, cols, labs = [], [], [], []
            for lab, r, c in entries:
                m, lo, hi = _metric_stat(r, key)
                vals.append(m)
                errs.append([max(m - lo, 0.0), max(hi - m, 0.0)] if np.isfinite(lo) and np.isfinite(hi) else [0.0, 0.0])
                cols.append(c)
                labs.append(lab)
            errs_arr = np.array(errs, dtype=float).T
            x = np.arange(3)
            ax.bar(x, vals, color=cols, alpha=0.88, edgecolor="#1F2937", yerr=errs_arr, capsize=4,
                   error_kw={"elinewidth": 1.2, "ecolor": "#111827"})
            ax.set_xticks(x)
            ax.set_xticklabels(labs, fontsize=8.5)
            for xi, v in zip(x, vals):
                if np.isfinite(v):
                    ax.annotate(f"{v:.3f}", (xi, v), ha="center", va="bottom", fontsize=7.8,
                                xytext=(0, 3), textcoords="offset points")
            b0, b1 = vals[0], vals[1]
            if np.isfinite(b0) and np.isfinite(b1) and b0 != 0:
                ax.text(0.98, 0.97, f"best vs zero-shot: {(b1 - b0) / abs(b0) * 100:+.1f}%", transform=ax.transAxes,
                        ha="right", va="top", fontsize=8, color="#111827",
                        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#9CA3AF", alpha=0.9))
            ax.set_title(f"{key} ({'↑' if _is_higher_better(key) else '↓'})")
        for extra in axes_flat[len(keys):]:
            extra.set_visible(False)
        fig.suptitle(
            f"Zero-shot OpenVLA vs Fine-tuned — {run_tag}\nDataset: {dataset_name} ({split}) | error bars = 95% bootstrap CI",
            fontsize=12, fontweight="bold", y=1.03,
        )
        fig.tight_layout()
        out_metrics = out_dir / f"zero_shot_vs_finetuned_{run_tag}_{dataset_name}_{split}.svg"
        fig.savefig(out_metrics, dpi=300)
        plt.close(fig)

    # ---- 2) per-DoF
    out_dof = None
    if "dof_mae" in baseline and all("dof_mae" in r for r in finetuned):
        best_dof = min(finetuned, key=lambda r: float(np.mean(r["dof_mae"])))
        labels = [r"$\Delta x$", r"$\Delta y$", r"$\Delta z$", r"$\Delta r_x$", r"$\Delta r_y$", r"$\Delta r_z$"]
        fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12.2, 4.4))
        x = np.arange(6)
        w = 0.26
        for ax, field, title in ((ax_a, "dof_mae", "MAE"), (ax_b, "dof_rmse", "RMSE")):
            ax.bar(x - w, baseline[field], w, color=c_zs, alpha=0.88, edgecolor="#1F2937", label="Zero-shot")
            ax.bar(x, best_dof[field], w, color=c_best, alpha=0.88, edgecolor="#1F2937",
                   label=f"Best FT ({_ckpt_label(best_dof)})")
            ax.bar(x + w, last[field], w, color=c_last, alpha=0.88, edgecolor="#1F2937",
                   label=f"Last FT ({_ckpt_label(last)})")
            ax.set_xticks(x)
            ax.set_xticklabels(labels)
            ax.set_ylabel(f"{title} (norm. action)")
            ax.set_title(f"Per-DoF {title}: Zero-shot vs Fine-tuned (↓)")
            ax.legend(fontsize=8.2)
        fig.suptitle(f"Per-DoF Action Error — {run_tag} | {dataset_name} ({split})",
                     fontsize=11.5, fontweight="bold", y=1.02)
        fig.tight_layout()
        out_dof = out_dir / f"zero_shot_vs_finetuned_dof_{run_tag}_{dataset_name}_{split}.svg"
        fig.savefig(out_dof, dpi=300)
        plt.close(fig)

    return out_metrics, out_dof


def plot_single_checkpoint_summary(
    metrics: dict,
    summary: dict,
    model_name: str,
    dataset_name: str,
    split: str,
    out_dir: Path,
) -> None:
    """Dashboard opzionale per singolo checkpoint (--per_model_plots)."""
    flat_m = flatten(metrics)
    keys = _filter_plottable_scalar_keys(flat_m, summary)
    if not keys:
        return
    _apply_thesis_style()
    fig, ax = plt.subplots(figsize=(8.2, max(3.6, 0.42 * len(keys))))
    y = np.arange(len(keys))
    vals = [summary[k]["mean"] if k in summary else flat_m.get(k, np.nan) for k in keys]
    colors = [_group_color(k) for k in keys]
    ax.barh(y, vals, color=colors, alpha=0.85, edgecolor="#1F2937")
    ax.set_yticks(y)
    ax.set_yticklabels(keys)
    ax.invert_yaxis()
    ax.set_title(f"{model_name}\n{dataset_name} ({split})")
    fig.tight_layout()
    fig.savefig(out_dir / f"summary_{split}.svg", dpi=300)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(
        description="Valuta automaticamente TUTTI i checkpoint di una training run e plotta le statistiche finali."
    )
    ap.add_argument("--run", "--run_filter", dest="run", type=str, default=None,
                    help="Nome (o sottostringa) della training run di cui valutare tutti i checkpoint")
    ap.add_argument("--dataset", type=str, default=None,
                    help="Sottostringa del nome del dataset (es. 'v9.0_base'): evita il prompt interattivo, "
                         "utile per lanciare piu' valutazioni in parallelo")
    ap.add_argument("--split", type=str, default="val", choices=["val", "train", "test"])
    ap.add_argument("--stride", type=int, default=1,
                    help="Campiona 1 frame ogni N timestep (es. --stride 2 o 3 = 2x/3x piu' veloce mantenendo tutti gli episodi)")
    ap.add_argument("--max_demos", type=int, default=None, help="Limita opzionalmente il numero di episodi")
    ap.add_argument("--num_gpus", type=int, default=None,
                    help="Numero di GPU da usare in parallelo sui checkpoint (default: tutte le GPU visibili)")
    ap.add_argument("--zero_shot", action=argparse.BooleanOptionalAction, default=True,
                    help="Valuta anche OpenVLA base (senza adapter) come baseline e produce i grafici di confronto")
    ap.add_argument("--zero_shot_unnorm_key", type=str, default=None,
                    help="AVANZATO: unnorm_key diverso da settings.unnorm_key per la baseline. Normalmente NON serve: "
                         "le statistiche del tuo dataset vengono registrate sul modello base automaticamente")
    ap.add_argument("--dataset_stats", type=Path, default=None,
                    help="Percorso di dataset_statistics.json del tuo dataset (default: cercato automaticamente "
                         "nei checkpoint della run). Serve a de-normalizzare il modello base con le TUE statistiche")
    ap.add_argument("--adapters_dir", type=Path, default=Path(settings.adapters_root))
    ap.add_argument("--skip_done", action=argparse.BooleanOptionalAction, default=True,
                    help="Riusa i JSON gia' calcolati per checkpoint gia' valutati su questo dataset/split/stride")
    ap.add_argument("--per_model_plots", action=argparse.BooleanOptionalAction, default=False,
                    help="Salva anche un grafico individuale dentro la cartella di ogni singolo checkpoint")
    args = ap.parse_args()

    script_dir = Path(__file__).parent.resolve()
    thesis_root = script_dir.parents[1]
    hdf5_root = thesis_root / "hdf5_data"

    split_filename = f"{args.split}.hdf5"
    available_ds = sorted(
        [p for p in hdf5_root.iterdir()
         if p.is_dir() and ((p / "splits" / split_filename).is_file() or (p / split_filename).is_file())],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not available_ds:
        raise RuntimeError(f"No dataset with {split_filename} was found!")

    print("=" * 68)
    print("Available datasets:")
    for i, p in enumerate(available_ds):
        print(f"[{i}] {p.name}")
    if args.dataset:
        matches = [i for i, p in enumerate(available_ds) if args.dataset in p.name]
        if len(matches) != 1:
            raise ValueError(f"--dataset '{args.dataset}' corrisponde a {len(matches)} dataset "
                             f"(serve esattamente 1): {[available_ds[i].name for i in matches]}")
        ds_idx = matches[0]
        print(f"\nDataset scelto da --dataset: [{ds_idx}] {available_ds[ds_idx].name}")
    else:
        ds_choice = input("\nChosen dataset index (Enter => Latest): ").strip()
        ds_idx = int(ds_choice) if ds_choice else 0
    if not 0 <= ds_idx < len(available_ds):
        raise ValueError("Invalid dataset index!")

    dataset_dir = available_ds[ds_idx]
    eval_file = dataset_dir / "splits" / split_filename
    if not eval_file.is_file():
        eval_file = dataset_dir / split_filename

    # 1) Seleziona la training run -> prende TUTTI i suoi N checkpoint in ordine di step
    run_tag, models = select_run_checkpoints(args.adapters_dir, args.run)
    print("=" * 68)
    print(f"Training run selezionata: {run_tag} ({len(models)} checkpoint)")
    for i, m in enumerate(models):
        print(f"  [{i:02d}] step={str(m['step']):<7} {m['name']}")
    print("=" * 68)

    # 1b) Baseline zero-shot (OpenVLA base): viene valutata insieme ai checkpoint, con la stessa pipeline/cache
    eval_models = list(models)
    if args.zero_shot:
        zs_unnorm = args.zero_shot_unnorm_key or settings.unnorm_key
        zs_stats = args.dataset_stats or find_dataset_statistics(models)
        zs_name = ZERO_SHOT_NAME
        if zs_stats:
            # la baseline dipende dalle statistiche di de-normalizzazione: cache separata per ogni set di statistiche
            try:
                with open(zs_stats, encoding="utf-8") as f:
                    entry = json.load(f)[zs_unnorm]
                zs_name += "_" + hashlib.sha1(json.dumps(entry, sort_keys=True).encode()).hexdigest()[:8]
            except (OSError, KeyError, ValueError):
                pass
        eval_models.insert(0, {
            "run": run_tag,
            "name": zs_name,
            "path": None,
            "step": 0,
            "mtime": 0.0,
            "zero_shot": True,
            "unnorm_key": zs_unnorm,
            "stats_path": str(zs_stats) if zs_stats else None,
        })
        print(f"[Zero-shot] dataset_statistics.json: {eval_models[0]['stats_path'] or 'NON TROVATO'}")

    # 2) Controlla cache per checkpoint gia' valutati con stessa config
    results: list[dict] = []
    pending_models: list[dict] = []
    if args.skip_done:
        for m in eval_models:
            ep_dir = thesis_root / "evaluations" / m["name"]
            ep_json = ep_dir / f"offline_per_episode_{dataset_dir.name}_{args.split}.json"
            if not ep_json.is_file():  # compatibilita' con i file vecchi (nome senza dataset): validi solo se il dataset coincide
                ep_json = ep_dir / f"offline_per_episode_{args.split}.json"
            if ep_json.is_file():
                try:
                    with open(ep_json, encoding="utf-8") as f:
                        cached = json.load(f)
                    if (
                        cached.get("dataset") == dataset_dir.name
                        and cached.get("stride", 1) == max(1, args.stride)
                        and cached.get("max_demos") == args.max_demos
                        and "pooled" in cached
                        and "summary" in cached
                    ):
                        item = {
                            "run": m["run"],
                            "name": m["name"],
                            "path": str(m["path"]) if m["path"] is not None else None,
                            "step": m["step"],
                            "zero_shot": bool(m.get("zero_shot", False)),
                            "pooled": cached["pooled"],
                            "episode_summary": cached["summary"],
                        }
                        if "dof_mae" in cached and "dof_rmse" in cached:
                            item["dof_mae"] = cached["dof_mae"]
                            item["dof_rmse"] = cached["dof_rmse"]
                        results.append(item)
                        continue
                except Exception:
                    pass
            pending_models.append(m)
    else:
        pending_models = list(eval_models)

    if results:
        print(f"[Cache] Ricaricati {len(results)}/{len(eval_models)} modelli gia' valutati.")

    # 3) Valuta tutti i checkpoint mancanti (caricando e preprocessando il dataset 1 sola volta)
    if pending_models:
        cached_data = load_preprocessed_dataset(eval_file, max_demos=args.max_demos, stride=args.stride)
        print(f"Frame pronti in RAM: {len(cached_data['images'])} (stride={cached_data['stride']})")

        avail_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        n_workers = min(len(pending_models), args.num_gpus or max(1, avail_gpus))

        if n_workers > 1 and avail_gpus >= n_workers:
            print(f"[Parallel] Distribuzione di {len(pending_models)} checkpoint su {n_workers} GPU...")
            shards = [pending_models[g::n_workers] for g in range(n_workers)]
            ctx = mp.get_context("spawn")
            with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as pool:
                futures = [
                    pool.submit(
                        _eval_checkpoint_shard,
                        g,
                        shards[g],
                        cached_data,
                        dataset_dir.name,
                        args.split,
                        str(thesis_root),
                        args.per_model_plots,
                    )
                    for g in range(n_workers)
                ]
                for fut in futures:
                    results.extend(fut.result())
        else:
            results.extend(
                _eval_checkpoint_shard(
                    None,
                    pending_models,
                    cached_data,
                    dataset_dir.name,
                    args.split,
                    str(thesis_root),
                    args.per_model_plots,
                )
            )

    # Separa baseline zero-shot e checkpoint fine-tunati (ordinati per step crescente)
    baseline = next((r for r in results if r.get("zero_shot")), None)
    results = [r for r in results if not r.get("zero_shot")]
    results.sort(key=lambda r: (r["step"] is None, r["step"] if r["step"] is not None else 0, r["name"]))

    # 4) Salva JSON riepilogativo della run + PLOT FINALI di tutte le statistiche lungo gli N checkpoint
    evals_root = thesis_root / "evaluations"
    evals_root.mkdir(parents=True, exist_ok=True)
    summary_json = evals_root / f"run_summary_{run_tag}_{dataset_dir.name}_{args.split}.json"
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "run": run_tag,
                "dataset": dataset_dir.name,
                "split": args.split,
                "stride": max(1, args.stride),
                "n_checkpoints": len(results),
                "zero_shot": baseline,
                "checkpoints": results,
            },
            f,
            indent=4,
            ensure_ascii=False,
        )

    plot_main = plot_run_metrics_across_checkpoints(results, run_tag, dataset_dir.name, args.split, evals_root, baseline)
    plot_dof = plot_run_dof_progression(results, run_tag, dataset_dir.name, args.split, evals_root, baseline)
    plot_cmp = plot_cmp_dof = None
    if baseline is not None and results:
        print_comparison_table(baseline, results)
        plot_cmp, plot_cmp_dof = plot_zero_shot_vs_finetuned(
            baseline, results, run_tag, dataset_dir.name, args.split, evals_root
        )

    print("\n" + "=" * 68)
    print(f"Valutazione completata per {len(results)} checkpoint della run '{run_tag}'.")
    print(f"JSON riepilogativo: {summary_json}")
    if plot_main:
        print(f"Grafico statistiche (MAE, RMSE, Gripper, ...): {plot_main}")
    if plot_dof:
        print(f"Grafico errori per-DoF lungo gli step:          {plot_dof}")
    if plot_cmp:
        print(f"Confronto zero-shot vs fine-tuned (metriche):   {plot_cmp}")
    if plot_cmp_dof:
        print(f"Confronto zero-shot vs fine-tuned (per-DoF):    {plot_cmp_dof}")
    print("=" * 68)


if __name__ == "__main__":
    main()