#!/usr/bin/env python3
"""Cross-analyze OpenVLA checkpoints using W&B validation logs and offline evals.

The script intentionally keeps the following evidence sources separate:
  * W&B validation metrics: validation split associated with the training run.
  * Offline clean metrics: generalization to the common clean evaluation dataset.
  * Offline full-DR metrics: robustness on the common full-domain-randomization dataset.

Within each source, metrics are converted to ordinal ranks. The final cross-rank is
an equal-weight mean of the available source-group ranks, so raw metrics with
incompatible scales are never averaged together.

Only numeric checkpoints are ranked. Non-numeric aliases such as best_chkpt are
included in the CSV when their offline metrics match a numeric checkpoint, but
are not counted as independent candidates.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Optional


# Offline metrics: (key in episode_summary, lower_is_better)
OFFLINE_METRICS = {
    "arm_mae": ("arm.mae", True),
    "translation_mae": ("arm.translation_mae", True),
    "rotation_mae": ("arm.rotation_mae", True),
    "direction_cosine": ("arm.direction_cosine", False),
    "gripper_macro_f1": ("gripper.macro_f1", False),
}

# W&B primary metrics. Keep this group intentionally compact: validation L1
# and action accuracy capture complementary aspects without giving multiple
# correlated loss components disproportionate weight.
WANDB_PRIMARY_METRICS = {
    "val_l1_loss": ("val/l1_loss", True),
    "val_action_accuracy": ("val/action_accuracy", False),
}

# Other W&B metrics are reported as diagnostics, not included in the score.
WANDB_DIAGNOSTIC_KEYS = {
    "val_loss": "val/loss",
    "val_custom_loss": "val/loss_custom",
    "val_translation_l1": "val/l1_translation_norm",
    "val_rotation_l1": "val/l1_rotation_norm",
    "val_gripper_accuracy": "val/gripper_accuracy",
    "train_loss_at_val_step": "train_loss",
    "train_action_accuracy_at_val_step": "action_accuracy",
}


def finite_number(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def get_mean(summary: dict, key: str) -> Optional[float]:
    value = summary.get(key)
    if isinstance(value, dict):
        return finite_number(value.get("mean"))
    return finite_number(value)


def resolve_checkpoint_step(item: dict) -> Optional[int]:
    """Use explicit step first, then infer it from common checkpoint name formats."""
    step = finite_number(item.get("step"))
    if step is not None:
        return int(step)

    searchable = " ".join(str(item.get(k) or "") for k in ("name", "path"))
    patterns = [
        r"(?:^|[^0-9])(\d+)_chkpt(?:$|[^A-Za-z0-9])",
        r"(?:^|[^A-Za-z0-9])step[_-]?(\d+)(?:$|[^0-9])",
        r"(?:^|[^0-9])(\d+)_(?:checkpoint|ckpt)(?:$|[^A-Za-z0-9])",
    ]
    for pattern in patterns:
        matches = re.findall(pattern, searchable, flags=re.IGNORECASE)
        if matches:
            return int(matches[-1])
    return None


def load_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"File non trovato: {path}")
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as exc:
        raise ValueError(f"JSON non valido in {path}: {exc}") from exc


def load_wandb_history(path: Path) -> dict[int, dict]:
    raw = load_json(path)
    if isinstance(raw, dict):
        # Support common wrappers around exported W&B history.
        for key in ("history", "records", "data"):
            if isinstance(raw.get(key), list):
                raw = raw[key]
                break
    if not isinstance(raw, list):
        raise ValueError("Il JSON W&B deve contenere una lista di record (o history/records/data).")

    by_step: dict[int, dict] = {}
    for row in raw:
        if not isinstance(row, dict):
            continue
        s = finite_number(row.get("_step"))
        if s is None:
            s = finite_number(row.get("step"))
        if s is None:
            continue
        step = int(s)
        # The export may contain multiple records at one step. Prefer the one
        # containing the largest number of populated validation metrics.
        old = by_step.get(step)
        val_count = sum(finite_number(row.get(k)) is not None for k, _ in WANDB_PRIMARY_METRICS.values())
        old_count = sum(finite_number(old.get(k)) is not None for k, _ in WANDB_PRIMARY_METRICS.values()) if old else -1
        if old is None or val_count >= old_count:
            by_step[step] = row

    return by_step


def match_wandb(step: int, history: dict[int, dict], max_gap: int) -> tuple[Optional[int], Optional[dict], str]:
    if step in history:
        return step, history[step], "exact"
    if max_gap <= 0 or not history:
        return None, None, "missing"
    nearest = min(history, key=lambda s: (abs(s - step), s > step, s))
    if abs(nearest - step) <= max_gap:
        return nearest, history[nearest], "nearest"
    return None, None, "missing"


def average_rank(values: list[Optional[float]], lower_is_better: bool) -> list[Optional[float]]:
    """Average ranks (ties get mean rank); missing values remain None."""
    valid = [(i, v) for i, v in enumerate(values) if v is not None and math.isfinite(v)]
    result: list[Optional[float]] = [None] * len(values)
    if not valid:
        return result
    valid.sort(key=lambda pair: pair[1], reverse=not lower_is_better)
    pos = 0
    while pos < len(valid):
        end = pos + 1
        # Relative tolerance avoids unstable near-equal floating-point rank splits.
        while end < len(valid) and math.isclose(valid[end][1], valid[pos][1], rel_tol=1e-10, abs_tol=1e-12):
            end += 1
        avg = ((pos + 1) + end) / 2.0
        for idx, _ in valid[pos:end]:
            result[idx] = avg
        pos = end
    return result


def offline_rows(path: Path, label: str) -> tuple[dict, list[dict]]:
    data = load_json(path)
    if not isinstance(data, dict) or not isinstance(data.get("checkpoints"), list):
        raise ValueError(f"{path} non sembra un run_summary offline: manca la lista 'checkpoints'.")

    parsed: list[dict] = []
    for item in data["checkpoints"]:
        if not isinstance(item, dict) or item.get("zero_shot"):
            continue
        step = resolve_checkpoint_step(item)
        summary = item.get("episode_summary") or item.get("summary") or {}
        values = {out_key: get_mean(summary, metric_key)
                  for out_key, (metric_key, _) in OFFLINE_METRICS.items()}
        parsed.append({
            "step": step,
            "checkpoint_name": item.get("name") or item.get("path") or f"checkpoint_{step}",
            "checkpoint_path": item.get("path"),
            "source_label": label,
            "source_dataset": data.get("dataset"),
            "source_run": data.get("run"),
            "metrics": values,
        })
    numeric = [r for r in parsed if r["step"] is not None]
    if not numeric:
        raise ValueError(f"Nessun checkpoint con step numerico trovato in {path}.")

    # Avoid silently merging an unrelated run's offline evaluation.
    run_names = {r["source_run"] for r in numeric if r["source_run"]}
    if len(run_names) > 1:
        raise ValueError(f"Il file {path} contiene più nomi di run: {sorted(run_names)}")
    return data, parsed


def rank_offline_group(records_by_step: dict[int, dict], label: str) -> None:
    steps = sorted(records_by_step)
    rank_arrays = {}
    for key, (_, lower) in OFFLINE_METRICS.items():
        values = [records_by_step[s]["metrics"].get(key) for s in steps]
        rank_arrays[key] = average_rank(values, lower)

    for i, step in enumerate(steps):
        ranks = [rank_arrays[k][i] for k in OFFLINE_METRICS]
        valid = [r for r in ranks if r is not None]
        records_by_step[step][f"{label}_rank"] = sum(valid) / len(valid) if valid else None
        for key in OFFLINE_METRICS:
            records_by_step[step][f"{label}_{key}_rank"] = rank_arrays[key][i]


def metric_fingerprint(record: dict) -> tuple:
    vals = record.get("metrics", {})
    return tuple(round(vals.get(k), 10) if vals.get(k) is not None else None for k in OFFLINE_METRICS)


def find_alias_target(alias: dict, numeric_records: list[dict]) -> Optional[int]:
    alias_fp = metric_fingerprint(alias)
    if all(v is None for v in alias_fp):
        return None
    for record in numeric_records:
        if metric_fingerprint(record) == alias_fp:
            return record["step"]
    return None


def safe_slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_") or "analysis"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Cross-analysis W&B validation + offline clean/full-DR per selezionare checkpoint OpenVLA."
    )
    parser.add_argument("--wandb-log", type=Path, required=True, help="JSON esportato da W&B per questa run.")
    parser.add_argument("--offline-clean", type=Path, required=True, help="run_summary JSON valutato sul dataset clean.")
    parser.add_argument("--offline-full-dr", type=Path, default=None, help="run_summary JSON valutato sul dataset full-DR (opzionale).")
    parser.add_argument("--train-domain", default="unspecified", help="Descrizione del dominio/dataset di training, solo metadato.")
    parser.add_argument("--top", type=int, default=2, help="Numero di checkpoint da proporre (default: 2).")
    parser.add_argument("--max-step-gap", type=int, default=0,
                        help="Tolleranza per associare il log W&B più vicino se lo step non coincide. Default 0 = solo match esatto.")
    parser.add_argument("--weight-clean", type=float, default=1.0, help="Peso del gruppo offline clean (default: 1).")
    parser.add_argument("--weight-full-dr", type=float, default=1.0, help="Peso del gruppo offline full-DR (default: 1).")
    parser.add_argument("--weight-wandb", type=float, default=1.0, help="Peso del gruppo W&B validation (default: 1).")
    parser.add_argument("--out-dir", type=Path, default=None, help="Cartella output; default: cartella del JSON clean.")
    args = parser.parse_args()

    if args.top < 1:
        parser.error("--top deve essere >= 1")
    if args.max_step_gap < 0:
        parser.error("--max-step-gap non può essere negativo")
    weights = {"clean": args.weight_clean, "full_dr": args.weight_full_dr, "wandb": args.weight_wandb}
    if any(v < 0 for v in weights.values()) or not any(v > 0 for v in weights.values()):
        parser.error("I pesi devono essere >= 0 e almeno uno deve essere > 0")

    clean_data, clean_parsed = offline_rows(args.offline_clean, "clean")
    run_name = clean_data.get("run") or args.wandb_log.stem.removesuffix("_log")
    if args.offline_full_dr:
        full_data, full_parsed = offline_rows(args.offline_full_dr, "full_dr")
        if clean_data.get("run") and full_data.get("run") and clean_data["run"] != full_data["run"]:
            raise ValueError(
                "I due JSON offline non appartengono alla stessa run: "
                f"clean={clean_data['run']!r}, full-DR={full_data['run']!r}"
            )
    else:
        full_data, full_parsed = None, []

    # Merge checkpoints by their numeric training step. Clean is the anchor set.
    records: dict[int, dict] = {}
    for item in clean_parsed:
        if item["step"] is None:
            continue
        step = item["step"]
        records[step] = {
            "step": step,
            "checkpoint_name": item["checkpoint_name"],
            "checkpoint_path": item["checkpoint_path"],
            "clean_dataset": item["source_dataset"],
            "full_dr_dataset": None,
            "offline_clean_metrics": dict(item["metrics"]),
            "offline_full_dr_metrics": {},
        }

    # Attach full-DR results. A missing step is left missing; it is never filled
    # with a value from a different checkpoint.
    full_by_step = {r["step"]: r for r in full_parsed if r["step"] is not None}
    unmatched_full = sorted(set(full_by_step) - set(records))
    for step, rec in records.items():
        item = full_by_step.get(step)
        if item:
            rec["full_dr_dataset"] = item["source_dataset"]
            rec["offline_full_dr_metrics"] = dict(item["metrics"])

    # Rank the two offline domains independently.
    clean_rank_input = {
        step: {"metrics": rec["offline_clean_metrics"]} for step, rec in records.items()
    }
    rank_offline_group(clean_rank_input, "clean")
    full_rank_input = {
        step: {"metrics": rec["offline_full_dr_metrics"]} for step, rec in records.items()
    }
    if args.offline_full_dr:
        rank_offline_group(full_rank_input, "full_dr")

    history = load_wandb_history(args.wandb_log)
    val_points = sum(
        any(finite_number(row.get(key)) is not None for key, _ in WANDB_PRIMARY_METRICS.values())
        for row in history.values()
    )
    unmatched_wandb = []
    for step, rec in records.items():
        rec.update(clean_rank_input[step])
        if args.offline_full_dr:
            rec.update(full_rank_input[step])
        matched_step, wb, match_type = match_wandb(step, history, args.max_step_gap)
        rec["wandb_matched_step"] = matched_step
        rec["wandb_match"] = match_type
        rec["wandb_metrics"] = {}
        if wb is None:
            unmatched_wandb.append(step)
            continue
        for out_key, (wb_key, _) in WANDB_PRIMARY_METRICS.items():
            rec["wandb_metrics"][out_key] = finite_number(wb.get(wb_key))
        for out_key, wb_key in WANDB_DIAGNOSTIC_KEYS.items():
            rec[out_key] = finite_number(wb.get(wb_key))

    # W&B ranks are computed only among checkpoints for which that metric exists.
    ordered_steps = sorted(records)
    wb_metric_ranks = {}
    for out_key, (_, lower) in WANDB_PRIMARY_METRICS.items():
        wb_metric_ranks[out_key] = average_rank(
            [records[s].get("wandb_metrics", {}).get(out_key) for s in ordered_steps], lower
        )
    for i, step in enumerate(ordered_steps):
        ranks = [wb_metric_ranks[k][i] for k in WANDB_PRIMARY_METRICS]
        valid = [r for r in ranks if r is not None]
        records[step]["wandb_rank"] = sum(valid) / len(valid) if valid else None
        for key in WANDB_PRIMARY_METRICS:
            records[step][f"wandb_{key}_rank"] = wb_metric_ranks[key][i]

    # Combine source-group ranks, not raw metrics. Each available source group
    # receives one user-configurable weight, preventing one source with several
    # correlated metrics from automatically dominating the decision.
    group_weights = {"clean": weights["clean"], "full_dr": weights["full_dr"], "wandb": weights["wandb"]}
    for step, rec in records.items():
        components = []
        for key in ("clean", "full_dr", "wandb"):
            rank_value = rec.get(f"{key}_rank")
            weight = group_weights[key]
            if rank_value is not None and weight > 0 and (key != "full_dr" or args.offline_full_dr):
                components.append((rank_value, weight))
        rec["cross_score"] = (
            sum(value * weight for value, weight in components) / sum(weight for _, weight in components)
            if components else None
        )
        rec["source_groups_used"] = "+".join(
            key for key in ("clean", "full_dr", "wandb")
            if rec.get(f"{key}_rank") is not None and group_weights[key] > 0
            and (key != "full_dr" or args.offline_full_dr)
        )

    ranked = [r for r in records.values() if r.get("cross_score") is not None]
    ranked.sort(key=lambda r: (r["cross_score"], r.get("clean_rank", float("inf")), r["step"]))
    for rank, rec in enumerate(ranked, start=1):
        rec["cross_rank"] = rank

    # Compute the top-N checkpoints for each individual evaluation source.
    top_per_source: dict[str, list[dict[str, Any]]] = {}
    for group in ("clean", "full_dr", "wandb"):
        candidates = [r for r in records.values() if r.get(f"{group}_rank") is not None]
        if candidates:
            candidates.sort(
                key=lambda r: (
                    r[f"{group}_rank"],
                    r["cross_score"] if r.get("cross_score") is not None else float("inf"),
                    r["step"],
                )
            )
            top_per_source[group] = [
                {
                    "rank_in_source": idx,
                    "step": r["step"],
                    "source_rank": r[f"{group}_rank"],
                    "cross_rank": r.get("cross_rank"),
                    "cross_score": r.get("cross_score"),
                }
                for idx, r in enumerate(candidates[: args.top], start=1)
            ]

    # Identify non-numeric entries such as best_chkpt as aliases when their
    # offline clean metrics exactly match a numeric checkpoint.
    numeric_clean = [r for r in clean_parsed if r["step"] is not None]
    aliases = []
    for item in clean_parsed:
        if item["step"] is not None:
            continue
        target = find_alias_target(item, numeric_clean)
        if target is not None and target in records:
            alias = dict(records[target])
            alias["step"] = ""
            alias["checkpoint_name"] = item["checkpoint_name"]
            alias["checkpoint_path"] = item["checkpoint_path"]
            alias["alias_of_step"] = target
            alias["is_alias"] = True
            aliases.append(alias)

    out_dir = args.out_dir or args.offline_clean.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = safe_slug(run_name)
    csv_path = out_dir / f"{stem}_cross_checkpoint_analysis.csv"
    json_path = out_dir / f"{stem}_cross_checkpoint_analysis.json"

    # Flatten the data for a portable CSV.
    fieldnames = [
        "cross_rank", "step", "checkpoint_name", "checkpoint_path", "is_alias", "alias_of_step",
        "cross_score", "source_groups_used", "clean_rank", "full_dr_rank", "wandb_rank",
        "clean_dataset", "full_dr_dataset", "wandb_matched_step", "wandb_match",
        "clean_arm_mae", "clean_translation_mae", "clean_rotation_mae", "clean_direction_cosine", "clean_gripper_macro_f1",
        "full_dr_arm_mae", "full_dr_translation_mae", "full_dr_rotation_mae", "full_dr_direction_cosine", "full_dr_gripper_macro_f1",
        "wandb_val_l1_loss", "wandb_val_action_accuracy", "wandb_val_loss", "wandb_val_custom_loss",
        "wandb_val_translation_l1", "wandb_val_rotation_l1", "wandb_val_gripper_accuracy",
        "train_loss_at_val_step", "train_action_accuracy_at_val_step",
    ]

    def flatten_record(rec: dict) -> dict:
        row = {k: rec.get(k) for k in fieldnames}
        row["is_alias"] = bool(rec.get("is_alias", False))
        for key in OFFLINE_METRICS:
            row[f"clean_{key}"] = rec.get("offline_clean_metrics", {}).get(key)
            row[f"full_dr_{key}"] = rec.get("offline_full_dr_metrics", {}).get(key)
        for key in WANDB_PRIMARY_METRICS:
            row[f"wandb_{key}"] = rec.get("wandb_metrics", {}).get(key)
        for key in WANDB_DIAGNOSTIC_KEYS:
            row[f"wandb_{key}"] = rec.get(key)
        # The diagnostic train fields are intentionally not treated as validation.
        return row

    csv_rows = [flatten_record(r) for r in ranked] + [flatten_record(r) for r in aliases]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(csv_rows)

    report = {
        "run": run_name,
        "train_domain_note": args.train_domain,
        "wandb_log": str(args.wandb_log.resolve()),
        "offline_clean": {"file": str(args.offline_clean.resolve()), "dataset": clean_data.get("dataset")},
        "offline_full_dr": ({"file": str(args.offline_full_dr.resolve()), "dataset": full_data.get("dataset")}
                             if args.offline_full_dr else None),
        "scoring": {
            "method": "mean of per-source average ranks; raw metrics are not mixed",
            "offline_metrics": list(OFFLINE_METRICS.keys()),
            "wandb_primary_metrics": list(WANDB_PRIMARY_METRICS.keys()),
            "weights": weights,
            "max_step_gap": args.max_step_gap,
            "top": args.top,
        },
        "top_per_source": top_per_source,
        "ranked_checkpoints": [
            {"rank": r["cross_rank"], "step": r["step"], "cross_score": r["cross_score"],
             "clean_rank": r.get("clean_rank"), "full_dr_rank": r.get("full_dr_rank"),
             "wandb_rank": r.get("wandb_rank"), "source_groups_used": r.get("source_groups_used"),
             "wandb_metrics": r.get("wandb_metrics", {})}
            for r in ranked
        ],
        "aliases": [{"name": a["checkpoint_name"], "alias_of_step": a["alias_of_step"]} for a in aliases],
        "warnings": [],
    }
    if not args.offline_full_dr:
        report["warnings"].append("Nessun JSON full-DR fornito: il ranking usa solo clean + W&B validation.")
    if unmatched_wandb:
        report["warnings"].append(f"Nessun match W&B per gli step: {unmatched_wandb}.")
    if unmatched_full:
        report["warnings"].append(f"Step presenti nel JSON full-DR ma non nel clean e quindi non inclusi: {unmatched_full}.")
    if len(history) == 0:
        report["warnings"].append("Non sono stati trovati record W&B con uno step valido.")

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\nRun: {run_name}")
    print(f"Training domain (nota): {args.train_domain}")
    print(f"Offline clean: {clean_data.get('dataset')}  ({len(records)} checkpoint numerici)")
    if full_data:
        print(f"Offline full-DR: {full_data.get('dataset')}")
    else:
        print("Offline full-DR: non fornito")
    exact_matches = sum(r.get("wandb_match") == "exact" for r in records.values())
    nearest_matches = sum(r.get("wandb_match") == "nearest" for r in records.values())
    print(f"W&B: {len(history)} record totali, {val_points} con metriche validation; "
          f"match esatti {exact_matches}/{len(records)}, nearest {nearest_matches}")
    print("\nTOP CHECKPOINT (cross-rank)")
    print("rank | step  | score | clean-rank | full-DR-rank | W&B-rank | val L1   | val acc")
    for rec in ranked[:args.top]:
        wm = rec.get("wandb_metrics", {})
        fmt = lambda x: "-" if x is None else f"{x:.5f}"
        print(f"{rec['cross_rank']:>4} | {rec['step']:>5} | {rec['cross_score']:>5.2f} | "
              f"{fmt(rec.get('clean_rank')):>10} | {fmt(rec.get('full_dr_rank')):>12} | "
              f"{fmt(rec.get('wandb_rank')):>8} | {fmt(wm.get('val_l1_loss')):>8} | "
              f"{fmt(wm.get('val_action_accuracy'))}")

    # Also show the top-N checkpoints from each available evaluation source. This
    # helps keep strong domain-specific candidates in the shortlist when W&B
    # validation, clean offline, and full-DR offline favor different checkpoints.
    print(f"\nMIGLIORI PER SINGOLA FONTE (top {args.top})")
    for group in ("clean", "full_dr", "wandb"):
        entries = top_per_source.get(group)
        if entries:
            formatted = ", ".join(
                f"#{e['rank_in_source']} step {e['step']} (rank {e['source_rank']:.2f})"
                for e in entries
            )
            print(f"{group:>8}: {formatted}")

    if report["warnings"]:
        print("\nNOTE")
        for warning in report["warnings"]:
            print(f"- {warning}")
    if aliases:
        print("\nAlias esclusi come candidati indipendenti:")
        for alias in aliases:
            print(f"- {alias['checkpoint_name']} -> step {alias['alias_of_step']}")

    print(f"\nCSV:  {csv_path}")
    print(f"JSON: {json_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERRORE: {exc}", file=sys.stderr)
        raise SystemExit(2)