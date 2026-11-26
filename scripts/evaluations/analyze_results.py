"""
analyze_results.py

Joins the OFFLINE metrics (dataloader_offline_eval.py -> offline_summary_*.json) with the ONLINE simulation results
(evaluate_model.py -> <adapter>/evaluation_results.json) and produces what you need for the thesis:

  1. success rate of every checkpoint, with a Wilson 95% confidence interval
  2. average performance per dataset version (mean +- std ACROSS checkpoints)
  3. does the offline metric predict the online success? Spearman rank correlation + scatter plots

Usage:
    PYTHONPATH=. python analyze_results.py --offline_summary evaluations/offline_summary_<dataset>_validation.json
"""

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

import scripts.expert.settings as settings


def wilson(k: int, n: int, z: float = 1.96):
    """Wilson score interval for a success rate k/n (much better than the normal approximation for small n)."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def online_stats(adapter_dir: Path):
    f = adapter_dir / "evaluation_results.json"
    if not f.is_file():
        return None
    with open(f, encoding="utf-8") as fh:
        res = json.load(fh)
    k = sum(1 for r in res if r.get("success") is True)
    n = sum(1 for r in res if r.get("success") in (True, False))
    if n == 0:
        return None
    lo, hi = wilson(k, n)
    return {"successes": k, "episodes": n, "success_rate": k / n, "success_ci95": [lo, hi]}


def correlate(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 4 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return {"n": int(len(x)), "rho": None, "p": None}
    rho, p = spearmanr(x, y)
    return {"n": int(len(x)), "rho": float(rho), "p": float(p)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline_summary", type=Path, required=True)
    ap.add_argument("--adapters_dir", type=Path, default=Path(settings.adapters_root),
                    help="Dove stanno gli adapter (e i loro evaluation_results.json)")
    ap.add_argument("--metrics", nargs="+", default=["arm.translation_mae", "arm.rotation_mae", "gripper.macro_f1"],
                    help="Metriche offline da correlare con la success rate")
    ap.add_argument("--out", type=Path, default=Path("analysis"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    with open(args.offline_summary, encoding="utf-8") as f:
        offline = json.load(f)

    # ---- one row per checkpoint: offline metrics + online success
    rows, missing = [], []
    for ver, block in offline.items():
        for m in block["models"]:
            on = online_stats(args.adapters_dir / m["name"])
            if on is None:
                missing.append(m["name"])
                continue
            rows.append({"version": ver, "name": m["name"], "step": m["step"], "verdict": m["verdict"],
                         **{f"offline.{k}": v for k, v in m["metrics"].items()}, **on})

    if missing:
        print(f"[!] {len(missing)} checkpoint senza evaluation_results.json (non inclusi): {', '.join(missing[:5])}"
              + (" ..." if len(missing) > 5 else ""))
    if not rows:
        raise SystemExit("Nessun checkpoint con risultati sia offline che online.")

    # ---- CSV with everything
    keys = sorted({k for r in rows for k in r if k != "success_ci95"} | {"ci_low", "ci_high"})
    with open(args.out / "checkpoints.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            out = {k: v for k, v in r.items() if k != "success_ci95"}
            out["ci_low"], out["ci_high"] = r["success_ci95"]
            w.writerow(out)

    # ---- per-version averages (across checkpoints)
    by_version = {}
    for ver in dict.fromkeys(r["version"] for r in rows):
        rs = [r for r in rows if r["version"] == ver]
        sr = np.array([r["success_rate"] for r in rs])
        entry = {"n_checkpoints": len(rs),
                 "success_rate_mean": float(sr.mean()),
                 "success_rate_std": float(sr.std(ddof=1)) if len(rs) > 1 else 0.0,
                 "episodes_per_checkpoint": [r["episodes"] for r in rs],
                 "checkpoints": [{"name": r["name"], "step": r["step"], "success_rate": r["success_rate"],
                                  "success_ci95": r["success_ci95"]} for r in rs]}
        for k in sorted(k for k in rs[0] if k.startswith("offline.")):
            vals = np.array([r[k] for r in rs if k in r], dtype=float)
            entry[f"{k}_mean"], entry[f"{k}_std"] = float(vals.mean()), float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        by_version[ver] = entry
    with open(args.out / "online_by_version.json", "w", encoding="utf-8") as f:
        json.dump(by_version, f, indent=4, ensure_ascii=False)

    # ---- offline -> online correlation
    corr = {}
    print("\n" + "=" * 70)
    print(f"{'metric':<32}{'scope':<12}{'n':>4}{'rho':>9}{'p':>9}")
    print("=" * 70)
    for metric in args.metrics:
        col = f"offline.{metric}"
        if col not in rows[0]:
            print(f"[!] Metrica '{metric}' non trovata nel riepilogo offline (chiavi: {[k for k in rows[0] if k.startswith('offline.')][:6]}...)")
            continue
        x = [r[col] for r in rows]
        y = [r["success_rate"] for r in rows]
        corr[metric] = {"all": correlate(x, y)}
        for ver in by_version:
            rs = [r for r in rows if r["version"] == ver]
            corr[metric][ver] = correlate([r[col] for r in rs], [r["success_rate"] for r in rs])
        for scope, c in corr[metric].items():
            rho = f"{c['rho']:.3f}" if c["rho"] is not None else "n/d"
            p = f"{c['p']:.3f}" if c["p"] is not None else "n/d"
            print(f"{metric:<32}{scope:<12}{c['n']:>4}{rho:>9}{p:>9}")

        # scatter plot: one point per checkpoint, coloured by dataset version
        fig, ax = plt.subplots(figsize=(5.5, 4))
        for ver in by_version:
            rs = [r for r in rows if r["version"] == ver]
            ax.errorbar([r[col] for r in rs], [r["success_rate"] for r in rs],
                        yerr=[[r["success_rate"] - r["success_ci95"][0] for r in rs],
                              [r["success_ci95"][1] - r["success_rate"] for r in rs]],
                        fmt="o", capsize=2, label=ver)
        c = corr[metric]["all"]
        ax.set_xlabel(metric)
        ax.set_ylabel("Online success rate")
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(f"Spearman rho = {c['rho']:.2f} (n={c['n']})" if c["rho"] is not None else "n too small for rho")
        ax.legend(title="Dataset")
        fig.savefig(args.out / f"scatter_{metric.replace('.', '_')}.svg", bbox_inches="tight")
        plt.close(fig)

    with open(args.out / "correlation.json", "w", encoding="utf-8") as f:
        json.dump(corr, f, indent=4, ensure_ascii=False)

    print("=" * 70)
    print("Per versione (media tra checkpoint):")
    for ver, e in by_version.items():
        print(f"  {ver:<14} success {e['success_rate_mean'] * 100:5.1f}% +- {e['success_rate_std'] * 100:4.1f}"
              f"  ({e['n_checkpoints']} checkpoint)")
    print(f"\nSalvati in: {args.out.resolve()}")
    print("Nota: per una metrica d'errore (MAE) ti aspetti rho NEGATIVO; per F1/accuracy rho POSITIVO.")


if __name__ == "__main__":
    main()