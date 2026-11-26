import os
os.environ["USE_TF"] = "0"  # Disabilita i warning di TensorFlow

import argparse
import io
import json
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

import scripts.expert.settings as settings
from scripts.evaluations.vla_runtime import SwappableVLA
from scripts.metrics.offline_metrics import compute_metrics, save_metrics


# --------------------------------------------------------------------------- preprocessing
def prepare_frame(image: np.ndarray, jpeg: bool = True, out_size: int = 224, area_scale: float = 0.9) -> np.ndarray:
    """
    Same preprocessing as the ONLINE evaluation (evaluate_model.prepare_rgb): JPEG round trip + 90%-area center crop.
    keep this in sync with prepare_rgb! The only difference is that we do NOT call to_dataset_image(): the frames
    stored in the HDF5 are already in dataset format.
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


class HDF5OfflineDataset(Dataset):
    """
    Un puntatore (demo, timestep, istruzione) per ogni frame, cosi' __getitem__ e' O(1).
    Il file HDF5 viene aperto pigramente in ogni worker (h5py non e' fork-safe).
    """
    def __init__(self, hdf5_path, max_demos=None):
        self.hdf5_path = hdf5_path
        self.samples = []

        with h5py.File(self.hdf5_path, "r") as f:
            demos = sorted(f["data"].keys())
            if max_demos is not None:
                demos = demos[:max_demos]

            for demo_name in demos:
                num_frames = len(f["data"][demo_name]["actions_openvla"])
                instruction = f["data"][demo_name].attrs["language_instruction"]
                if isinstance(instruction, bytes):
                    instruction = instruction.decode("utf-8")
                for t in range(num_frames):
                    self.samples.append((demo_name, t, instruction))

        self.file = None

    def __len__(self):
        return len(self.samples)

    def close(self):
        if self.file is not None:
            self.file.close()
            self.file = None

    def __getitem__(self, idx):
        if self.file is None:
            self.file = h5py.File(self.hdf5_path, "r")

        demo_name, t, instruction = self.samples[idx]
        image = prepare_frame(self.file["data"][demo_name]["obs"]["agentview_rgb"][t])
        gt_action = np.asarray(self.file["data"][demo_name]["actions_openvla"][t], dtype=np.float32)
        return image, instruction, gt_action, demo_name, t


def custom_collate_fn(batch):
    images = [item[0] for item in batch]
    instructions = [item[1] for item in batch]
    gt_actions = np.stack([item[2] for item in batch])
    demo_names = [item[3] for item in batch]
    timesteps = [item[4] for item in batch]
    return images, instructions, gt_actions, demo_names, timesteps

def _norm_ver(v: str) -> str:
    v = v.lower().lstrip("v")
    while v.endswith(".0"):
        v = v[:-2]
    return v

# --------------------------------------------------------------------------- model selection
def models_from_queue(queue_path: Path, categories, versions, top_n, adapters_dir: Path) -> list[dict]:
    """Legge la coda raggruppata per versione (nuovo formato) e prende i migliori `top_n` PER VERSIONE."""
    with open(queue_path, encoding="utf-8") as f:
        queue = json.load(f)

    wanted, selected = set(categories), []
    wanted_versions = {_norm_ver(v) for v in versions} if versions else None
    for ver, block in queue.items():                      # versioni gia' ordinate: la piu' recente per prima
        if wanted_versions and _norm_ver(ver) not in wanted_versions:
            continue
        picked = 0
        for e in block["models"]:                          # gia' ordinati per priorita'
            if e["verdict"] not in wanted:
                continue
            if top_n is not None and picked >= top_n:
                break
            picked += 1                                    # contato PRIMA del controllo su disco (come load_queue online)

            path = Path(e["adapter_path"]) if e.get("adapter_path") else None
            if (path is None or not path.is_dir()) and e.get("name"):
                path = adapters_dir / e["name"]
            if path is None or not (path / "adapter_config.json").is_file():
                print(f"[Queue] Adapter non trovato su disco, salto: {e['run']} step {e['step']}")
                continue
            selected.append({"version": ver, "name": path.name, "path": path,
                             "step": e["step"], "verdict": e["verdict"]})

    if not selected:
        print("[Queue] Nothing selected. Versions in the queue:")
        for ver, block in queue.items():
            print(f"   {ver:<14} {block['counts']}")
        print(f"[Queue] Requested versions={versions}, categories={sorted(wanted)}")
    
    return selected


def models_latest(adapters_dir: Path, n: int) -> list[dict]:
    paths = sorted(
        [p for p in adapters_dir.iterdir() if p.is_dir() and "chkpt" in p.name and (p / "adapter_config.json").is_file()],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )[:n]
    return [{"version": "all", "name": p.name, "path": p, "step": None, "verdict": None} for p in paths]


# --------------------------------------------------------------------------- statistics
def flatten(d: dict, prefix: str = "") -> dict:
    """{'arm': {'mae': 0.1}} -> {'arm.mae': 0.1}. Tiene solo le foglie scalari (liste/matrici di confusione escluse)."""
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        elif isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
            out[key] = float(v)
    return out


def bootstrap_ci(x: np.ndarray, n_boot: int = 2000, seed: int = 0):
    """IC 95% della media: ricampiona gli episodi con reinserimento."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def summarize(rows: dict) -> dict:
    """rows: {nome: {metrica: valore}} -> {metrica: {mean, std, ci95, n}} (media sugli elementi di rows)."""
    out = {}
    for k in sorted({k for r in rows.values() for k in r}):
        x = np.array([r[k] for r in rows.values() if k in r and np.isfinite(r[k])], dtype=float)
        if len(x) == 0:
            continue
        lo, hi = bootstrap_ci(x)
        out[k] = {"mean": float(x.mean()), "std": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
                  "ci95": [lo, hi], "n": int(len(x))}
    return out


def per_episode_metrics(gt: np.ndarray, pred: np.ndarray, demos: list) -> dict:
    demos_arr = np.asarray(demos)
    rows = {}
    for d in dict.fromkeys(demos):
        m = demos_arr == d
        try:
            rows[d] = flatten(compute_metrics(gt[m], pred[m]))
        except Exception as e:                              # es. episodio con una sola classe di gripper
            print(f"  [!] Metriche non calcolabili per {d}: {e}")
    return rows


def summarize_by_version(results: list[dict]) -> dict:
    """Media e deviazione standard TRA CHECKPOINT, per versione dataset (quello che ti serve per la tesi)."""
    by_ver: dict[str, list] = {}
    for r in results:
        by_ver.setdefault(r["version"], []).append(r)

    out = {}
    for ver, rs in by_ver.items():
        rows = {r["name"]: r["pooled"] for r in rs}
        out[ver] = {
            "n_models": len(rs),
            "metrics_across_checkpoints": summarize(rows),
            "models": [{"name": r["name"], "step": r["step"], "verdict": r["verdict"], "metrics": r["pooled"]} for r in rs],
        }
    return out


# --------------------------------------------------------------------------- sanity check
def sanity_check(host: SwappableVLA, dataset: HDF5OfflineDataset, n: int):
    """Batched prediction vs. the official single-sample predict_action: devono coincidere (a meno di rumore bf16)."""
    n = min(n, len(dataset))
    items = [dataset[i] for i in range(n)]
    dataset.close()                                          # un handle h5py aperto NON deve finire nei worker (fork)
    images, instr = [it[0] for it in items], [it[1] for it in items]

    batched = host.predict_batch(images, instr, settings.unnorm_key)
    single = np.stack([host.predict_single_official(im, ins, settings.unnorm_key) for im, ins in zip(images, instr)])
    diff = np.abs(batched - single)
    same_rows = float(np.mean(np.all(diff < 1e-6, axis=1)))
    print(f"[Sanity] {n} frame | righe identiche: {same_rows * 100:.0f}% | max |diff|: {diff.max():.6f}")
    if same_rows < 0.9:
        print("[Sanity] ATTENZIONE: il batch differisce dal predict_action ufficiale. Controlla prima di fidarti dei numeri!")


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Valutazione offline (open-loop) di checkpoint OpenVLA LoRA in batch.")
    ap.add_argument("--split", type=str, default="val", choices=["val", "train", "test"])
    ap.add_argument("--max_demos", type=int, default=None, help="Numero massimo di episodi")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--adapters_dir", type=Path, default=Path(settings.adapters_root))
    ap.add_argument("--queue", type=Path, default=None, help="JSON di analyze_checkpoints.py (raggruppato per versione)")
    ap.add_argument("--categories", nargs="+", default=["SICURO", "POTREI"],
                    choices=["SICURO", "POTREI", "NON DOVREI", "INCOMPLETO"])
    ap.add_argument("--top_n", type=int, default=None, help="Con --queue: i migliori N checkpoint PER VERSIONE")
    ap.add_argument("--versions", nargs="+", default=None, help="Con --queue: solo queste versioni (es. v4 v3.1)")
    ap.add_argument("--n_models", type=int, default=None, help="Senza --queue: ultimi N adapter")
    ap.add_argument("--sanity", type=int, default=0, help="Confronta batch vs predict_action ufficiale su N frame")
    args = ap.parse_args()

    script_dir = Path(__file__).parent.resolve()
    thesis_root = script_dir.parents[1]
    hdf5_root = thesis_root / "hdf5_data"

    split_filename = f"{args.split}.hdf5"
    available = sorted(
        [p for p in hdf5_root.iterdir()
         if p.is_dir() and ((p / "splits" / split_filename).is_file() or (p / split_filename).is_file())],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not available:
        raise RuntimeError(f"No dataset with {split_filename} was found!")

    print("=" * 60)
    print("Available datasets:")
    for i, p in enumerate(available):
        print(f"[{i}] {p.name}")
    choice = input("\nChosen dataset index (Enter => Choose the latest): ").strip()
    index = int(choice) if choice else 0
    if not 0 <= index < len(available):
        raise ValueError("Invalid dataset index chosen!")

    dataset_dir = available[index]
    eval_file = dataset_dir / "splits" / split_filename
    if not eval_file.is_file():
        eval_file = dataset_dir / split_filename

    # ---- which checkpoints
    if args.queue:
        models = models_from_queue(args.queue, args.categories, args.versions, args.top_n, args.adapters_dir)
    else:
        n = args.n_models if args.n_models is not None else int(input("How many models you want to test? "))
        models = models_latest(args.adapters_dir, n)
    if not models:
        raise RuntimeError(f"No adapter to evaluate was found at: {args.adapters_dir}!")

    print("=" * 60)
    for i, m in enumerate(models):
        print(f"[Model-{i}] ({m['version']}) {m['name']}  {m['verdict'] or ''}")
    print("=" * 60)

    # ---- data (one dataset/dataloader for all the checkpoints)
    print("\nInizializzazione Dataset HDF5...")
    dataset = HDF5OfflineDataset(eval_file, args.max_demos)
    print(f"Totale frame da valutare: {len(dataset)}")

    # ---- model: the 7B base is loaded ONCE, adapters are swapped
    host = SwappableVLA(settings.openvla_path)

    if args.sanity:
        host.swap(models[0]["path"])
        sanity_check(host, dataset, args.sanity)

    dataloader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers,
                            collate_fn=custom_collate_fn, shuffle=False)

    results = []
    for i, m in enumerate(models):
        print("=" * 60)
        print(f"[Model-{i}] ({m['version']}) {m['name']}")
        print("=" * 60)

        host.swap(m["path"])

        all_gt, all_pred, all_demos = [], [], []
        start = time.time()
        for images, instructions, gt_actions, demo_names, _ in tqdm(dataloader, desc="Inferenza Batch", leave=False):
            pred = host.predict_batch(images, instructions, settings.unnorm_key)
            all_pred.append(pred)
            all_gt.append(gt_actions)
            all_demos.extend(demo_names)
        elapsed = time.time() - start
        print(f"[Inferenza Completata] {len(dataset) / elapsed:.2f} FPS")

        all_gt = np.concatenate(all_gt).astype(np.float32)
        all_pred = np.concatenate(all_pred).astype(np.float32)

        # 1) Metriche "pooled" su tutti i frame (come prima, per compatibilita' con save_metrics)
        metrics = compute_metrics(all_gt, all_pred)
        results_dir = thesis_root / "evaluations" / m["name"]
        save_metrics(m["name"], dataset_dir.name, args.split, metrics, results_dir)

        # 2) Metriche PER EPISODIO + media/std/IC95 bootstrap sugli episodi
        rows = per_episode_metrics(all_gt, all_pred, all_demos)
        summary = summarize(rows)
        results_dir.mkdir(parents=True, exist_ok=True)
        with open(results_dir / f"offline_per_episode_{args.split}.json", "w", encoding="utf-8") as f:
            json.dump({"dataset": dataset_dir.name, "split": args.split, "per_episode": rows, "summary": summary},
                      f, indent=4, ensure_ascii=False)

        results.append({**m, "path": str(m["path"]), "pooled": flatten(metrics)})

        print(f"Evaluated frames: {metrics['num_frames']} in {len(rows)} episodi")
        for key in ("arm.translation_mae", "arm.rotation_mae", "gripper.accuracy", "gripper.macro_f1"):
            if key in summary:
                s = summary[key]
                print(f"  {key:<22} {s['mean']:.4f} +- {s['std']:.4f}   IC95 [{s['ci95'][0]:.4f}, {s['ci95'][1]:.4f}]")

    # ---- riepilogo per versione dataset (media tra checkpoint)
    out_file = thesis_root / "evaluations" / f"offline_summary_{dataset_dir.name}_{args.split}.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(summarize_by_version(results), f, indent=4, ensure_ascii=False)
    print(f"\nRiepilogo per versione salvato in: {out_file}")

    dataset.close()
    del host
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()