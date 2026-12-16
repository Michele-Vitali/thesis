"""
inspect_dataset.py - Report on a P-Rob3 demonstration dataset (HDF5).

Prints, in order: global metadata, HDF5 structure (root + first demo), episode statistics,
image format of every camera, action ranges and the per-phase breakdown
(frames, share, frames per episode, open/closed gripper, no-op frames, episodes missing the phase).
Useful to catch format errors, bad phase distributions or recording problems before training.

Usage:
    python inspect_dataset.py path/dataset.hdf5
"""

import sys
from collections import Counter
from pathlib import Path

import h5py
import numpy as np

PHASES = ["approach", "descend", "grasp", "lift", "transport", "lower", "release"]
ACTION_NAMES = ["dx", "dy", "dz", "drx", "dry", "drz", "gripper"]
ACTION_TOL = 1e-4  # arm action norm below this is considered "zero" (same value as the expert)


def section(title):
    print(f"\n=== {title} ===")


def pct(part, whole):
    return part / whole * 100.0 if whole else 0.0


def print_tree(group, prefix=""):
    """HDF5 tree with shapes and dtypes."""
    items = list(group.items())
    for i, (key, obj) in enumerate(items):
        last = i == len(items) - 1
        connector = "└── " if last else "├── "
        if isinstance(obj, h5py.Dataset):
            print(f"{prefix}{connector}{key}  shape={obj.shape} dtype={obj.dtype}")
        else:
            print(f"{prefix}{connector}{key}/")
            print_tree(obj, prefix + ("    " if last else "│   "))


def rgb_keys(obs):
    """Image observations: 4D datasets (T, H, W, C) whose name mentions rgb/image."""
    return [k for k, v in obs.items()
            if isinstance(v, h5py.Dataset) and v.ndim == 4 and ("rgb" in k.lower() or "image" in k.lower())]


def no_op_mask(actions):
    """OpenVLA-style no-op: arm action ~ 0 and gripper command unchanged from the previous frame."""
    arm_still = np.linalg.norm(actions[:, :6], axis=1) < ACTION_TOL
    gripper_same = np.concatenate(([False], np.abs(np.diff(actions[:, 6])) < ACTION_TOL))
    return arm_still & gripper_same


def main():
    path = Path(sys.argv[1] if len(sys.argv) > 1 else input("Path of the HDF5 dataset: "))
    if not path.is_file() or path.suffix not in (".h5", ".hdf5"):
        raise SystemExit(f"Not a valid HDF5 file: {path}")

    with h5py.File(path, "r") as f:
        data = f["data"]
        demos = list(data.keys())
        print(f"Dataset: {path.resolve()}  ({path.stat().st_size / 1e9:.2f} GB)")

        section("GLOBAL METADATA")
        for k, v in data.attrs.items():
            print(f"{k}: {v}")

        if not demos:
            print("\nNo episodes found.")
            return
        first = data[demos[0]]

        section(f"STRUCTURE (root, first demo '{demos[0]}' shown)")
        for k, obj in f.items():
            if k != "data":
                print(f"{k}/" if isinstance(obj, h5py.Group) else f"{k}  shape={obj.shape}")
        print(f"data/  ({len(demos)} demos)")
        print(f"└── {demos[0]}/")
        print_tree(first, "    ")
        if first.attrs:
            print("Demo attributes: " + ", ".join(first.attrs.keys()))

        # ---- single pass over all the episodes
        lengths, positions, instructions, objects, all_actions = [], [], Counter(), Counter(), []
        stats = {p: {"frames": 0, "open": 0, "closed": 0, "noop": 0, "missing": 0} for p in PHASES}
        unknown_phase = 0

        for name in demos:
            demo = data[name]
            actions = np.asarray(demo["actions"][:], dtype=np.float64)
            n = len(actions)
            phase_ids = demo["phase_id"][:].reshape(n).astype(int)
            closed = demo["gripper_command"][:].reshape(n, -1)[:, 0] == 0
            noop = no_op_mask(actions)

            for pid, phase in enumerate(PHASES):
                mask = phase_ids == pid
                s = stats[phase]
                s["frames"] += int(mask.sum())
                s["closed"] += int((mask & closed).sum())
                s["open"] += int((mask & ~closed).sum())
                s["noop"] += int((mask & noop).sum())
                s["missing"] += int(not mask.any())
            unknown_phase += int(((phase_ids < 0) | (phase_ids >= len(PHASES))).sum())

            lengths.append(n)
            all_actions.append(actions)
            instructions[demo.attrs.get("language_instruction", "<none>")] += 1
            objects[demo.attrs.get("object_name", "<none>")] += 1
            if "object_initial_position_m" in demo.attrs:
                positions.append(demo.attrs["object_initial_position_m"])

        lengths = np.asarray(lengths)
        total = int(lengths.sum())
        actions = np.concatenate(all_actions)

        section("EPISODES")
        print(f"Episodes: {len(demos)} | frames: {total}")
        print(f"Length (frames): mean={lengths.mean():.1f} | std={lengths.std():.1f} | "
              f"min={lengths.min()} | max={lengths.max()}")
        print(f"Objects: {dict(objects)}")
        print(f"Language instructions ({len(instructions)} unique):")
        for text, count in instructions.most_common():
            print(f"  {count:>5}x  {text}")
        if positions:
            pos = np.asarray(positions, dtype=float)
            print(f"Object initial position (m): mean={np.round(pos.mean(axis=0), 3)} | "
                  f"max distance from origin={np.linalg.norm(pos, axis=1).max():.3f}")

        section("IMAGES")
        obs = first["obs"]
        keys = rgb_keys(obs)
        if not keys:
            print("No image observations found in obs.")
        for k in keys:
            img = obs[k][0]
            _, h, w, c = obs[k].shape
            print(f"{k}: {w}x{h}, {c} channels, dtype={img.dtype}, "
                  f"first-frame range=[{img.min()}, {img.max()}], chunks={obs[k].chunks}, "
                  f"compression={obs[k].compression}")

        section("ACTIONS")
        print(f"Shape per frame: {actions.shape[1:]} | non-finite values: {int((~np.isfinite(actions)).sum())}")
        print(f"{'dim':<8} {'min':>9} {'p01':>9} {'mean':>9} {'p99':>9} {'max':>9}")
        names = ACTION_NAMES if actions.shape[1] == len(ACTION_NAMES) else [str(i) for i in range(actions.shape[1])]
        p01, p99 = np.percentile(actions, [1, 99], axis=0)
        for i, name in enumerate(names):
            col = actions[:, i]
            print(f"{name:<8} {col.min():>9.4f} {p01[i]:>9.4f} {col.mean():>9.4f} {p99[i]:>9.4f} {col.max():>9.4f}")

        section("PHASES")
        print(f"{'Phase':<10} {'Frames':>8} {'%':>7} {'/ep':>7} {'Open%':>7} {'Closed%':>8} "
              f"{'No-op':>7} {'No-op%':>7} {'Missing ep':>11}")
        tot = {k: sum(s[k] for s in stats.values()) for k in ("frames", "open", "closed", "noop")}
        rows = [(p.capitalize(), stats[p]) for p in PHASES] + [("TOTAL", {**tot, "missing": None})]
        for label, s in rows:
            missing = "" if s["missing"] is None else s["missing"]
            print(f"{label:<10} {s['frames']:>8} {pct(s['frames'], total):>6.2f}% {s['frames'] / len(demos):>7.2f} "
                  f"{pct(s['open'], s['frames']):>6.1f}% {pct(s['closed'], s['frames']):>7.1f}% "
                  f"{s['noop']:>7} {pct(s['noop'], s['frames']):>6.2f}% {missing:>11}")

        if tot["frames"] != total or unknown_phase:
            print(f"[WARNING] {total - tot['frames']} frames not covered by the known phases "
                  f"({unknown_phase} with an unknown phase_id).")
        else:
            print("All frames belong to a known phase.")


if __name__ == "__main__":
    main()