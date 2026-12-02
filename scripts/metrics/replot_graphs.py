#!/usr/bin/env python3
"""
Grafici da tesi: OpenVLA zero-shot vs fine-tuned, leggendo SOLO i JSON gia' generati
(nessuna GPU, nessun modello, nessun dataset).

Input : uno o piu' evaluations/run_summary_<run>_<dataset>_<split>.json
        (con piu' file i dataset vengono confrontati nello stesso grafico, es. Base e Light)

Figure combinate (<out>/):                         + ogni pannello anche singolo (<out>/singles/)
  arm_errors_ckpt_zero_comparison.pdf        Arm MAE, RMSE, vector error (--split_arm: trasl./rot. separati)
  cosine_ckpt_zero_comparison.pdf            Arm direction cosine
  gripper_metrics_ckpt_zero_comparison.pdf   accuracy, F1, precision, recall
  confusion_matrix_ckpt_zero_comparison.pdf  matrice di confusione del gripper
  arm_errors_curves_ / cosine_curves_ / gripper_curves_ckpt_zero_comparison.pdf   andamento sugli step

Esempi:
  python replot_thesis.py evaluations/run_summary_....json --list_keys     # controlla il matching delle chiavi
  python replot_thesis.py evaluations/run_summary_....json
  python replot_thesis.py A.json B.json --labels Base Light --ckpt last
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ============================================================================ CONFIG (modificabile)
C_ZS = "#9CA3AF"                      # zero-shot (grigio)
C_FT = "#2563EB"                      # fine-tuned (blu) con un solo dataset
DATASET_COLORS = ["#2563EB", "#059669", "#D97706", "#7C3AED"]

G_T = ("transl", "trans", "position", "xyz", "linear", "pos")      # alias gruppo "traslazione"
G_R = ("rot", "orient", "angular", "euler", "rpy")                 # alias gruppo "rotazione"
G_G = ("grip",)                                                    # alias gruppo "gripper"
G_A = ("arm", "overall", "total", "action")                        # alias gruppo "braccio aggregato"
AVOID_STAT = ("std", "median", "p90", "p95", "p99", "max", "min", "var")

# id, gruppo, alias del nome (in ordine di priorita'), titolo, higher_better, sezione
PANELS = [
    ("a_mae", G_A, ("mae",), "Arm MAE", False, "arm"),
    ("a_rmse", G_A, ("rmse",), "Arm RMSE", False, "arm"),
    ("a_vec", G_A, ("vec", "l2", "euclid", "norm"), "Arm vector err.", False, "arm"),
    ("t_mae", G_T, ("mae",), "Transl. MAE", False, "arm"),
    ("t_rmse", G_T, ("rmse",), "Transl. RMSE", False, "arm"),
    ("t_vec", G_T, ("vec", "l2", "euclid", "norm"), "Transl. vector err.", False, "arm"),
    ("r_mae", G_R, ("mae",), "Rot. MAE", False, "arm"),
    ("r_rmse", G_R, ("rmse",), "Rot. RMSE", False, "arm"),
    ("r_vec", G_R, ("vec", "l2", "euclid", "norm"), "Rot. vector err.", False, "arm"),
    ("t_cos", G_T, ("cos",), "Transl. cosine", True, "cos"),
    ("r_cos", G_R, ("cos",), "Rot. cosine", True, "cos"),
    ("g_acc", G_G, ("acc",), "Accuracy", True, "grip"),
    ("g_f1", G_G, ("f1",), "F1", True, "grip"),
    ("g_prec", G_G, ("prec",), "Precision", True, "grip"),
    ("g_rec", G_G, ("recall", "tpr", "sensitiv"), "Recall", True, "grip"),
]
CONF_NAMES = {"tp": ("tp", "true_pos", "true_positive"), "fp": ("fp", "false_pos", "false_positive"),
              "tn": ("tn", "true_neg", "true_negative"), "fn": ("fn", "false_neg", "false_negative")}
DOF_FALLBACK = {"a_mae": "dof_mae", "a_rmse": "dof_rmse"}   # se manca la chiave aggregata: calcolo dai 6 DoF del braccio
SUFFIX = "_ckpt_zero_comparison"                       # nome file: <parte_variabile>_ckpt_zero_comparison.pdf
PANEL_NAMES = {"a_mae": "arm_mae", "a_rmse": "arm_rmse", "a_vec": "arm_vector_err", "t_mae": "transl_mae", "t_rmse": "transl_rmse", "t_vec": "transl_vector_err",
               "r_mae": "rot_mae", "r_rmse": "rot_rmse", "r_vec": "rot_vector_err",
               "t_cos": "transl_cosine", "r_cos": "rot_cosine", "cos": "arm_cosine",
               "g_acc": "gripper_accuracy", "g_f1": "gripper_f1", "g_prec": "gripper_precision",
               "g_rec": "gripper_recall"}
N_NAMES = ("num_frames", "n_frames", "num_samples", "n_samples", "frames", "count", "n")


def style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9.5, "axes.titleweight": "bold",
        "axes.labelsize": 8.5, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "--", "axes.axisbelow": True,
        "legend.frameon": False, "legend.fontsize": 8, "savefig.bbox": "tight",
        "pdf.fonttype": 42, "svg.fonttype": "none",
    })


# ============================================================================ data helpers
def load_summary(path: Path, label: str | None, final_step: int | None) -> dict:
    d = json.loads(path.read_text(encoding="utf-8"))
    if not d.get("zero_shot"):
        raise SystemExit(f"[!] {path.name}: nessuna baseline zero-shot nel JSON (rilancia l'eval con --zero_shot).")
    ck = [dict(r) for r in d["checkpoints"]]
    numeric = sorted(r["step"] for r in ck if r.get("step") is not None)
    gap = int(np.median(np.diff(numeric))) if len(numeric) > 1 else 1000
    for r in ck:  # checkpoint senza step (es. 'openvla-7b' = salvataggio finale): lo metto in coda
        if r.get("step") is None:
            r["step"] = final_step if final_step else (numeric[-1] + gap if numeric else 0)
            r["_final"] = True
    ck.sort(key=lambda r: (r["step"], r.get("_final", False)))
    name = re.sub(r"_\d{8}_\d{6}_\d+$", "", d["dataset"])
    return {"label": label or name, "path": path, "zs": d["zero_shot"], "ck": ck}


def all_keys(D: dict) -> list[str]:
    r = D["ck"][0]
    return sorted({*r.get("pooled", {}), *r.get("episode_summary", {})})


def resolve(keys: list[str], groups: tuple | None, tails: tuple) -> str | None:
    for t in tails:
        cand = [k for k in keys
                if (groups is None or any(g in k.lower() for g in groups)) and t in k.lower().split(".")[-1]]
        if cand:
            good = [k for k in cand if not any(a in k.lower().split(".")[-1] for a in AVOID_STAT)]
            return sorted(good or cand, key=len)[0]
    return None


def resolve_exact(keys: list[str], names: tuple) -> str | None:
    cand = [k for k in keys if k.lower().split(".")[-1] in names]
    grip = [k for k in cand if "grip" in k.lower()]
    pool = grip or cand
    return sorted(pool, key=len)[0] if pool else None


def get(r: dict, key: str, pooled_only: bool) -> tuple[float, float, float]:
    """(valore, ci_lo, ci_hi): media per-episodio con IC95% se disponibile, altrimenti valore pooled."""
    if not pooled_only:
        ep = r.get("episode_summary", {}).get(key)
        if ep:
            return ep["mean"], ep["ci95"][0], ep["ci95"][1]
    v = r.get("pooled", {}).get(key, np.nan)
    return v, v, v


def val(r: dict, p: dict) -> tuple[float, float, float]:
    """Valore di un pannello: dalla chiave JSON, oppure (Arm MAE/RMSE) calcolato dai 6 DoF del braccio."""
    if p.get("key"):
        return get(r, p["key"], p["pooled"])
    arr = r.get(p["dof"])
    if not arr:
        return np.nan, np.nan, np.nan
    a = np.asarray(arr, float)
    v = float(a.mean()) if p["dof"] == "dof_mae" else float(np.sqrt((a ** 2).mean()))
    return v, v, v


def ck_tag(r: dict) -> str:
    return "final" if r.get("_final") else f"{r['step'] / 1000:g}k"


def pick_checkpoint(D: dict, panels: list[dict], mode: str) -> dict:
    ck = D["ck"]
    if mode == "last":
        return ck[-1]
    if mode == "best":
        p = next((p for p in panels if p["id"] == "t_mae"), None) or next((p for p in panels if not p["higher"]), None)
        if p is None:
            return ck[-1]
        vals = np.array([val(r, p)[0] for r in ck], dtype=float)
        return ck[int(np.nanargmin(vals))]
    s = int(float(mode[:-1]) * 1000) if mode.lower().endswith("k") else int(mode)
    return min(ck, key=lambda r: abs(r["step"] - s))


def change_txt(zs: float, ft: float, p: dict) -> str:
    if not (np.isfinite(zs) and np.isfinite(ft)):
        return ""
    if p["section"] == "grip":
        return f"{(ft - zs) * 100:+.0f} pp".replace("-", "−")
    if p["higher"]:
        return f"{ft - zs:+.2f}".replace("-", "−")
    return f"{(ft - zs) / abs(zs) * 100:+.0f}%".replace("-", "−") if zs else ""


def fmtv(v: float) -> str:
    return f"{v:.3g}"


def title_of(p: dict) -> str:
    return f"{p['title']} {'↑' if p['higher'] else '↓'}"


# ============================================================================ drawing: one panel
def draw_bars(ax, p, Ds, picks):
    multi, w = len(Ds) > 1, 0.36
    lo_all, hi_all = 0.0, 0.0
    for i, (D, P) in enumerate(zip(Ds, picks)):
        c_ft = DATASET_COLORS[i % len(DATASET_COLORS)] if multi else C_FT
        z, f = val(D["zs"], p), val(P, p)
        tops = []
        for off, (v, lo, hi), c in ((-w / 2, z, C_ZS), (w / 2, f, c_ft)):
            if not np.isfinite(v):
                continue
            err = None if p["pooled"] else [[max(v - lo, 0)], [max(hi - v, 0)]]
            ax.bar(i + off, v, w, color=c, edgecolor="#1F2937", linewidth=0.6, yerr=err, capsize=3,
                   error_kw={"elinewidth": 1, "ecolor": "#111827"})
            top = max(hi, v) if v >= 0 else min(lo, v)
            ax.annotate(fmtv(v), (i + off, top), xytext=(0, 2 if v >= 0 else -9), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7.5)
            tops.append(top)
            lo_all, hi_all = min(lo_all, lo, v), max(hi_all, hi, v)
    frac = p["higher"] and hi_all <= 1.15 and lo_all >= 0
    ax.set_ylim(lo_all * 1.25 if lo_all < 0 else 0, 1.12 if frac else hi_all * 1.15)
    if frac:
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    if lo_all < 0:
        ax.axhline(0, color="#111827", lw=0.8)
    ax.set_title(title_of(p))
    ax.set_xticks(range(len(Ds)) if multi else [])
    if multi:
        ax.set_xticklabels([D["label"] for D in Ds])
    ax.grid(axis="x", visible=False)


def draw_curve(ax, p, Ds, picks, logy=False):
    multi = len(Ds) > 1
    for i, (D, P) in enumerate(zip(Ds, picks)):
        c = DATASET_COLORS[i % len(DATASET_COLORS)] if multi else C_FT
        steps = np.array([r["step"] / 1000 for r in D["ck"]])
        S = np.array([val(r, p) for r in D["ck"]], dtype=float)
        ax.plot(steps, S[:, 0], "-", color=c, lw=1.6)
        for r, x, y in zip(D["ck"], steps, S[:, 0]):
            ax.plot(x, y, "s" if r.get("_final") else "o", color=c, ms=4 if r.get("_final") else 3)
        if not p["pooled"] and np.isfinite(S[:, 1]).all() and not np.allclose(S[:, 1], S[:, 0]):
            ax.fill_between(steps, S[:, 1], S[:, 2], color=c, alpha=0.15, lw=0)
        zv = val(D["zs"], p)[0]
        if np.isfinite(zv):
            ax.axhline(zv, color=c if multi else "#6B7280", ls="--", lw=1.3)
        pv = val(P, p)[0]
        ax.plot(P["step"] / 1000, pv, "*", color=c, ms=11, mec="#1F2937", mew=0.6, zorder=5)
    ax.set_title(title_of(p))
    ax.set_xlabel("Step (k)")
    if logy:
        ax.set_yscale("log")


def draw_confusion(ax, cm: np.ndarray, labels: tuple[str, str], title: str):
    pct = cm / cm.sum(axis=1, keepdims=True) * 100
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{pct[i, j]:.1f}%\n({int(round(cm[i, j])):,})", ha="center", va="center", fontsize=8,
                    color="white" if pct[i, j] > 55 else "#111827")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


# ============================================================================ figure assembly
def legend_handles(kind: str, Ds, picks):
    multi = len(Ds) > 1
    if kind == "bars":
        return [plt.Rectangle((0, 0), 1, 1, fc=C_ZS, ec="#1F2937", label="Zero-shot"),
                plt.Rectangle((0, 0), 1, 1, fc=C_FT if not multi else DATASET_COLORS[0], ec="#1F2937",
                              label="Fine-tuned" + ("" if multi else f" ({ck_tag(picks[0])})"))]
    h = ([plt.Line2D([], [], color=DATASET_COLORS[i % 4], lw=1.6, label=D["label"]) for i, D in enumerate(Ds)]
         if multi else [plt.Line2D([], [], color=C_FT, lw=1.6, label="Fine-tuned")])
    return h + [plt.Line2D([], [], color="#6B7280", ls="--", lw=1.3, label="Zero-shot"),
                plt.Line2D([], [], color="#6B7280", marker="*", ls="", ms=9, label="Compared ckpt")]


def save(fig, path_stem: Path, fmts: list[str]) -> None:
    for f in fmts:
        fig.savefig(f"{path_stem}.{f}", dpi=300)
    plt.close(fig)


def make_grid(rows: list[list[dict]], kind: str, Ds, picks, logy=False, cell=(2.4, 2.55)):
    ncols = max(len(r) for r in rows)
    fig, axes = plt.subplots(len(rows), ncols, figsize=(cell[0] * ncols + 0.3, cell[1] * len(rows) + 0.5),
                             squeeze=False)
    for ax in axes.ravel():
        ax.set_visible(False)
    for ri, row in enumerate(rows):
        for ci, p in enumerate(row):
            ax = axes[ri][ci]
            ax.set_visible(True)
            if kind == "bars":
                draw_bars(ax, p, Ds, picks)
            else:
                draw_curve(ax, p, Ds, picks, logy)
    fig.tight_layout()
    fig.legend(handles=legend_handles(kind, Ds, picks), loc="upper center", bbox_to_anchor=(0.5, 0.0),
               ncol=4 if kind == "curves" else 2)
    return fig


def single_panel(p, kind, Ds, picks, logy=False):
    fig, ax = plt.subplots(figsize=(2.9, 2.9))
    if kind == "bars":
        draw_bars(ax, p, Ds, picks)
    else:
        draw_curve(ax, p, Ds, picks, logy)
    fig.tight_layout()
    fig.legend(handles=legend_handles(kind, Ds, picks), loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2)
    return fig


def confusion_counts(r: dict, K: dict, keys: list[str]) -> tuple[np.ndarray | None, str]:
    """[[TN, FP], [FN, TP]]: da tp/fp/tn/fn se presenti, altrimenti ricostruita da accuracy, precision, recall, N."""
    pooled = r.get("pooled", {})
    ck = {n: resolve_exact(keys, a) for n, a in CONF_NAMES.items()}
    if all(ck.values()):
        v = {n: pooled.get(k, np.nan) for n, k in ck.items()}
        if all(np.isfinite(list(v.values()))):
            return np.array([[v["tn"], v["fp"]], [v["fn"], v["tp"]]], dtype=float), "counts"
    nk = resolve_exact(keys, N_NAMES)
    if not (nk and K.get("g_acc") and K.get("g_prec") and K.get("g_rec")):
        return None, "mancano tp/fp/tn/fn e (accuracy, precision, recall, N) per ricostruirla"
    N, acc = pooled.get(nk, np.nan), pooled.get(K["g_acc"], np.nan)
    P, R = pooled.get(K["g_prec"], np.nan), pooled.get(K["g_rec"], np.nan)
    if not all(np.isfinite([N, acc, P, R])) or P <= 0 or R <= 0:
        return None, "precision/recall nulle o non valide (impossibile ricostruire)"
    denom = (1 - P) / P + (1 - R) / R
    if denom <= 0:
        return None, "classificatore perfetto: tp non ricavabile da acc/prec/rec"
    tp = N * (1 - acc) / denom
    fp, fn = tp * (1 - P) / P, tp * (1 - R) / R
    return np.array([[N - tp - fp - fn, fp], [fn, tp]], dtype=float), "reconstructed"


# ============================================================================ main
def main() -> None:
    ap = argparse.ArgumentParser(description="Grafici tesi: zero-shot vs fine-tuned da run_summary_*.json")
    ap.add_argument("summaries", nargs="+", type=Path)
    ap.add_argument("--labels", nargs="*", default=None, help="etichette brevi dei dataset")
    ap.add_argument("--ckpt", default="last", help="checkpoint da confrontare: last | best | step (es. 60k)")
    ap.add_argument("--final_step", type=int, default=None,
                    help="step da assegnare al checkpoint senza numero (es. 90000); default: dopo l'ultimo step")
    ap.add_argument("--key", action="append", default=[], metavar="ID=KEY",
                    help="forza la chiave di un pannello, es. --key t_mae=translation.mae (ID in --list_keys)")
    ap.add_argument("--grip_labels", nargs=2, default=["Neg.", "Pos."], metavar=("NEG", "POS"),
                    help="nomi delle due classi gripper, es. --grip_labels Open Close")
    ap.add_argument("--fmt", nargs="+", default=["pdf"], help="formati di output (default: solo pdf)")
    ap.add_argument("--logy", action="store_true", help="asse y log nelle curve")
    ap.add_argument("--split_arm", action="store_true",
                    help="errori del braccio separati in traslazione/rotazione (default: Arm MAE/RMSE aggregati)")
    ap.add_argument("--no_curves", action="store_true", help="non generare i grafici 'curves' (andamento sugli step)")
    ap.add_argument("--no_singles", action="store_true", help="non salvare i pannelli singoli")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--list_keys", action="store_true")
    args = ap.parse_args()

    labels = args.labels or [None] * len(args.summaries)
    if len(labels) != len(args.summaries):
        raise SystemExit("[!] --labels deve avere tanti elementi quanti sono i summary")
    Ds = [load_summary(p, l, args.final_step) for p, l in zip(args.summaries, labels)]
    keys = all_keys(Ds[0])

    # --- risoluzione chiavi
    override = dict(kv.partition("=")[::2] for kv in args.key)
    for n, k in override.items():
        if k not in keys:
            raise SystemExit(f"[!] --key {n}={k}: chiave inesistente (vedi --list_keys)")
    panels, K = [], {}
    split = args.split_arm
    cos_key = override.get("cos") or resolve(keys, None, ("cos",))   # cosine unico del braccio (se esiste)
    hidden = set(("t_cos", "r_cos") if (cos_key and not split) else ())
    hidden |= {"a_mae", "a_rmse", "a_vec"} if split else {"t_mae", "t_rmse", "t_vec", "r_mae", "r_rmse", "r_vec"}
    has_dof = bool(Ds[0]["zs"].get("dof_mae")) and bool(Ds[0]["ck"][0].get("dof_mae"))
    for pid, grp, tails, title, higher, sec in PANELS:
        if pid in hidden:
            continue
        key = override.get(pid) or resolve(keys, grp, tails)
        K[pid] = key
        if key:
            panels.append(dict(id=pid, key=key, title=title, higher=higher, section=sec, pooled=(sec == "grip")))
        elif pid in DOF_FALLBACK and has_dof:
            panels.append(dict(id=pid, key=None, dof=DOF_FALLBACK[pid], title=title, higher=higher, section=sec,
                               pooled=True))
            K[pid] = f"(calcolato da {DOF_FALLBACK[pid]})"
    if cos_key and (not split or not (K.get("t_cos") or K.get("r_cos"))):
        panels.append(dict(id="cos", key=cos_key, title="Arm cosine", higher=True, section="cos", pooled=False))
        K["cos"] = cos_key

    print("\nMatching metriche -> chiavi JSON")
    for pid, *_ in PANELS:
        if pid in K:
            print(f"  {pid:7s} {K[pid] or '-- non trovata --'}")
    if "cos" in K:
        print(f"  {'cos':7s} {K['cos']}")
    if args.list_keys:
        print("\nChiavi disponibili:\n  " + "\n  ".join(keys))
        return

    picks = [pick_checkpoint(D, panels, args.ckpt) for D in Ds]
    out = args.out or (args.summaries[0].parent / "thesis_plots")
    singles = out / "singles"
    out.mkdir(parents=True, exist_ok=True)
    if not args.no_singles:
        singles.mkdir(exist_ok=True)

    print("\nZero-shot -> Fine-tuned")
    for D, P in zip(Ds, picks):
        print(f"  [{D['label']}] ckpt {ck_tag(P)}")
        for p in panels:
            z, f = val(D["zs"], p)[0], val(P, p)[0]
            print(f"    {p['title']:<20s} {z:9.4f} -> {f:9.4f}  {change_txt(z, f, p)}")

    style()
    by_id = {p["id"]: p for p in panels}

    def rows_of(ids_rows):
        rows = [[by_id[i] for i in r if i in by_id] for r in ids_rows]
        return [r for r in rows if r]

    groups = {
        "arm_errors": rows_of([["a_mae", "a_rmse", "a_vec"], ["t_mae", "t_rmse", "t_vec"], ["r_mae", "r_rmse", "r_vec"]]),
        "cosine": rows_of([["cos", "t_cos", "r_cos"]]),
        "gripper": rows_of([["g_acc", "g_f1", "g_prec", "g_rec"]]),
    }
    print(f"\nSalvo in {out}")
    plan = [("arm_errors", "arm_errors", "bars"), ("cosine", "cosine", "bars"),
            ("gripper_metrics", "gripper", "bars"), ("arm_errors_curves", "arm_errors", "curves"),
            ("cosine_curves", "cosine", "curves"), ("gripper_curves", "gripper", "curves")]
    for name, g, kind in plan:
        if kind == "curves" and args.no_curves:
            continue
        if not groups[g]:
            print(f"  [skip] {name}: nessuna metrica trovata")
            continue
        save(make_grid(groups[g], kind, Ds, picks, args.logy), out / (name + SUFFIX), args.fmt)
        print(f"  -> {name}{SUFFIX}")
    if not args.no_singles:
        for p in panels:
            for kind in (("bars",) if args.no_curves else ("bars", "curves")):
                inner = PANEL_NAMES[p["id"]] + ("_curve" if kind == "curves" else "")
                save(single_panel(p, kind, Ds, picks, args.logy), singles / (inner + SUFFIX), args.fmt)
        print(f"  -> singles/ ({2 * len(panels)} pannelli)")

    # --- matrice di confusione del gripper
    cms = []
    for D, P in zip(Ds, picks):
        cz, how_z = confusion_counts(D["zs"], K, keys)
        cf, how_f = confusion_counts(P, K, keys)
        cms.append((D, P, cz, cf, how_z, how_f))
    if all(c[2] is not None and c[3] is not None for c in cms):
        n = len(cms)
        fig, axes = plt.subplots(2, n, figsize=(2.9 * n + 0.2, 5.4), squeeze=False)   # righe: zero-shot / fine-tuned
        for i, (D, P, cz, cf, hz, hf) in enumerate(cms):
            pre = f"{D['label']} · " if n > 1 else ""
            draw_confusion(axes[0][i], cz, tuple(args.grip_labels), f"{pre}Zero-shot")
            draw_confusion(axes[1][i], cf, tuple(args.grip_labels), f"{pre}Fine-tuned ({ck_tag(P)})")
            if not args.no_singles:
                for cm, nm, tt in ((cz, "zero_shot", "Zero-shot"), (cf, "finetuned", f"Fine-tuned ({ck_tag(P)})")):
                    f1, a1 = plt.subplots(figsize=(2.7, 2.6))
                    draw_confusion(a1, cm, tuple(args.grip_labels), tt)
                    f1.tight_layout()
                    lab = f"{D['label']}_" if n > 1 else ""
                    save(f1, singles / f"confusion_{lab}{nm}{SUFFIX}", args.fmt)
        fig.tight_layout()
        save(fig, out / ("confusion_matrix" + SUFFIX), args.fmt)
        how = {c[4] for c in cms} | {c[5] for c in cms}
        print(f"  -> confusion_matrix{SUFFIX}" + ("  [matrice ricostruita da accuracy/precision/recall/N]" if "reconstructed" in how else ""))
    else:
        why = next(c[4] if c[2] is None else c[5] for c in cms if c[2] is None or c[3] is None)
        print(f"  [skip] 4_confusion: {why}")


if __name__ == "__main__":
    main()