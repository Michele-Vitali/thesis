import sys
from pathlib import Path

import h5py
import numpy as np

# frame_filter.py must live next to this file (scripts/dataset_utils/).
try:
    from scripts.dataset_utils.frame_filter import compute_keep_mask
except ImportError:
    from frame_filter import compute_keep_mask

PHASES = ['approach', 'descend', 'grasp', 'lift', 'transport', 'lower', 'release']
GRIPPER_PHASES = ('grasp', 'release')

# Same values used by the expert (movements.py).
ACTION_TOL = 1e-4          # arm action considered "zero"
FINGER_TOL = 1e-3          # finger joint change (rad) considered "not moving": keep it equal to GRIPPER_FINGER_THRESHOLD

# Thresholds used for the sensitivity sweep.
DELTA_THRESHOLDS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]

# Observation keys where the finger joint positions are looked up (first match wins).
FINGER_KEY_CANDIDATES = ['robot0_gripper_qpos', 'gripper_qpos', 'gripper_state', 'gripper_pos']


def new_accumulator():
    return {
        'phase': {
            phase: {'frames': 0, 'open': 0, 'closed': 0, 'legacy_noop': 0, 'aware_noop': 0}
            for phase in PHASES
        },
        'legacy_per_ep': [],
        'aware_per_ep': [],
        'frames_per_ep': {phase: [] for phase in GRIPPER_PHASES},
        'deltas': {phase: [] for phase in GRIPPER_PHASES},
        'candidate_deltas': [],
        'profile': {phase: {} for phase in GRIPPER_PHASES},
        'removed': 0,
        'grasp_after': [],
        'img': {},
    }


def find_finger_key(obs):
    """Find the observation key that holds the finger joint positions."""

    for key in FINGER_KEY_CANDIDATES:
        if key in obs:
            return key

    # Looser search: any non-image key mentioning the gripper and a position/state.
    for key in obs.keys():
        lowered = key.lower()
        if 'gripper' in lowered and ('qpos' in lowered or 'pos' in lowered or 'state' in lowered) and 'rgb' not in lowered:
            return key

    return None


def print_image_info(obs):
    """Print the image format once (first frame of the first demo)."""

    if 'agentview_rgb' not in obs:
        print("Image info skipped: 'agentview_rgb' not found in obs.")
        return

    from PIL import Image

    first_img = obs['agentview_rgb'][0]
    img = Image.fromarray(first_img)
    print(f"Image dimensions: {img.size}")
    print(f"Color mode: {img.mode}")
    print(f"In [0, 255] range? {'YES' if first_img.min() >= 0 and first_img.max() <= 255 else 'NO'}")
    print(f"Data type: {first_img.dtype}")
    print(f"Shape: {first_img.shape}")


def analyze_demo(demo, obs, finger_key, acc, rgb_keys=()):
    """
    Count the no-op frames of one demo with two criteria.

    Legacy (OpenVLA-style): arm action ~ 0 AND gripper command equal to the previous frame's one.

    Finger-aware (same rule as OSCMovementController.is_noop): the legacy rule AND the finger joints
    did not move since the previous recorded frame. A frame where the jaws are visibly moving is never a no-op.
    """

    actions = demo['actions'][:]
    n = len(actions)
    # Flatten to (n,): a (n, 1) array would silently broadcast against the (n,) masks below.
    phase_ids = demo['phase_id'][:].reshape(n).astype(int)
    gripper_command = demo['gripper_command'][:].reshape(n, -1)[:, 0]

    # ---------------- Legacy criterion (identical to the previous script) ----------------
    arm_still_legacy = np.linalg.norm(actions[:, :6], axis=1) < ACTION_TOL
    gripper_unchanged_legacy = np.concatenate(([False], np.abs(np.diff(actions[:, 6])) < ACTION_TOL))
    legacy_noop = arm_still_legacy & gripper_unchanged_legacy

    # ---------------- Finger-aware criterion ----------------
    aware_noop = None
    finger_delta = None
    arm_still = None
    gripper_unchanged = None

    if finger_key is not None:
        finger_qpos = np.asarray(obs[finger_key][:], dtype=float)

        if len(finger_qpos) != n:
            raise ValueError(f"'{finger_key}' has {len(finger_qpos)} samples but the demo has {n} actions!")

        finger_qpos = finger_qpos.reshape(n, -1)

        # Finger movement between the previous recorded observation and the current one.
        # The first frame has no previous frame: infinite delta => it is never a no-op.
        finger_delta = np.concatenate(([np.inf], np.max(np.abs(np.diff(finger_qpos, axis=0)), axis=1)))

        arm_still = np.all(np.abs(actions[:, :6]) <= ACTION_TOL, axis=1)
        gripper_unchanged = np.concatenate(([False], np.abs(np.diff(actions[:, 6])) <= ACTION_TOL))

        aware_noop = arm_still & gripper_unchanged & (finger_delta <= FINGER_TOL)

    # ---------------- Accumulate the statistics ----------------
    for phase_id, phase in enumerate(PHASES):
        mask = phase_ids == phase_id
        stats = acc['phase'][phase]

        stats['frames'] += int(mask.sum())
        stats['closed'] += int(np.sum(mask & (gripper_command == 0)))
        stats['open'] += int(np.sum(mask & (gripper_command != 0)))
        stats['legacy_noop'] += int(np.sum(mask & legacy_noop))

        if phase in GRIPPER_PHASES:
            acc['frames_per_ep'][phase].append(int(mask.sum()))

        if aware_noop is not None:
            stats['aware_noop'] += int(np.sum(mask & aware_noop))

            if phase in GRIPPER_PHASES:
                deltas = finger_delta[mask]
                acc['deltas'][phase].append(deltas[np.isfinite(deltas)])

                # Finger delta by position inside the phase (0 = first frame of the phase).
                for index, delta in enumerate(deltas):
                    if np.isfinite(delta):
                        acc['profile'][phase].setdefault(index, []).append(delta)

                # Frames that would be no-ops if we ignored the finger test.
                candidates = mask & arm_still & gripper_unchanged
                acc['candidate_deltas'].append(finger_delta[candidates])

    acc['legacy_per_ep'].append(int(legacy_noop.sum()))

    if aware_noop is not None:
        acc['aware_per_ep'].append(int(aware_noop.sum()))

    # ---------------- Effect of dropping the last Grasp frame ----------------
    grasp_id = PHASES.index('grasp')
    keep = compute_keep_mask(phase_ids, grasp_id=grasp_id)
    acc['removed'] += int((~keep).sum())
    acc['grasp_after'].append(int(np.sum((phase_ids == grasp_id) & keep)))

    compare_grasp_lift_images(obs, phase_ids, rgb_keys, acc)


def find_rgb_keys(obs):
    """All the image observations (4D datasets whose name mentions rgb/image)."""

    keys = []
    for key in obs.keys():
        lowered = key.lower()
        if ('rgb' in lowered or 'image' in lowered) and isinstance(obs[key], h5py.Dataset) and obs[key].ndim == 4:
            keys.append(key)
    return keys


def compare_grasp_lift_images(obs, phase_ids, rgb_keys, acc):
    """
    Mean absolute pixel difference (0-255) between a few frame pairs around the Grasp -> Lift boundary.
    Only 4 images per camera per episode are read.
    """

    grasp_indices = np.flatnonzero(phase_ids == PHASES.index('grasp'))
    lift_indices = np.flatnonzero(phase_ids == PHASES.index('lift'))

    if len(grasp_indices) < 2 or len(lift_indices) < 2:
        return

    last_grasp, prev_grasp = int(grasp_indices[-1]), int(grasp_indices[-2])
    first_lift, second_lift = int(lift_indices[0]), int(lift_indices[1])

    pairs = {
        'prev Grasp -> last Grasp': (prev_grasp, last_grasp),
        'last Grasp -> first Lift': (last_grasp, first_lift),
        'prev Grasp -> first Lift': (prev_grasp, first_lift),
        'first Lift -> second Lift': (first_lift, second_lift),
    }

    for key in rgb_keys:
        frames = {i: obs[key][i].astype(np.float32) for i in {prev_grasp, last_grasp, first_lift, second_lift}}

        for name, (a, b) in pairs.items():
            acc['img'].setdefault(key, {}).setdefault(name, []).append(float(np.mean(np.abs(frames[a] - frames[b]))))


def print_grasp_lift_report(acc, num_episodes, total_frames):
    print("\n=== GRASP -> LIFT BOUNDARY CHECK ===")

    for key, pairs in acc['img'].items():
        print(f"\n[{key}] mean abs pixel difference (0-255), median [p10 - p90] over episodes")

        for name, values in pairs.items():
            p10, p50, p90 = np.percentile(values, [10, 50, 90])
            note = "   <-- pair left after dropping the last Grasp frame" if name == 'prev Grasp -> first Lift' else ""
            print(f"  {name:<26} {p50:>7.2f}  [{p10:.2f} - {p90:.2f}]{note}")

    print("\nHow to read it:")
    print("- If 'last Grasp -> first Lift' is much SMALLER than the other pairs, those two frames are near-duplicates")
    print("  with conflicting labels (arm still vs lift): that is the frame the filter removes.")
    print("- 'prev Grasp -> first Lift' should be clearly larger: the remaining pair is distinguishable.")

    grasp_after = np.asarray(acc['grasp_after'])
    print("\n=== AFTER DROPPING THE LAST GRASP FRAME ===")
    print(f"Frames removed: {acc['removed']} ({acc['removed'] / num_episodes:.2f} per episode)")
    print(f"Total frames: {total_frames} -> {total_frames - acc['removed']}")
    print(f"Grasp frames per episode: mean={grasp_after.mean():.2f} | min={grasp_after.min()} | max={grasp_after.max()}")


def percent(part, whole):
    return (part / whole * 100.0) if whole else 0.0


def print_phase_table(acc, total_frames, num_episodes, has_aware):
    print("\nPhase stats:")

    header = f"{'Phase':<10} {'Frames':>8} {'%':>7} {'/ep':>7} {'Open%':>7} {'Close%':>7} {'Legacy no-op':>13}"
    if has_aware:
        header += f" {'Aware no-op':>12} {'Aware/ep':>9}"
    print(header)

    for phase in PHASES:
        s = acc['phase'][phase]
        line = (
            f"{phase.capitalize():<10} {s['frames']:>8} {percent(s['frames'], total_frames):>6.2f}% "
            f"{s['frames'] / num_episodes:>7.2f} {percent(s['open'], s['frames']):>6.1f}% "
            f"{percent(s['closed'], s['frames']):>6.1f}% {s['legacy_noop']:>13}"
        )
        if has_aware:
            line += f" {s['aware_noop']:>12} {s['aware_noop'] / num_episodes:>9.2f}"
        print(line)

    analyzed = sum(s['frames'] for s in acc['phase'].values())
    open_total = sum(s['open'] for s in acc['phase'].values())
    closed_total = sum(s['closed'] for s in acc['phase'].values())
    legacy_total = sum(s['legacy_noop'] for s in acc['phase'].values())
    aware_total = sum(s['aware_noop'] for s in acc['phase'].values())

    total_line = (
        f"{'TOTAL':<10} {analyzed:>8} {100.0:>6.2f}% {analyzed / num_episodes:>7.2f} "
        f"{percent(open_total, analyzed):>6.1f}% {percent(closed_total, analyzed):>6.1f}% {legacy_total:>13}"
    )
    if has_aware:
        total_line += f" {aware_total:>12} {aware_total / num_episodes:>9.2f}"
    print(total_line)

    print(f"Analyzed all? {'YES' if total_frames == analyzed else 'NO'}")

    return legacy_total, aware_total


def print_finger_analysis(acc):
    """Distribution of the finger deltas in the gripper phases and threshold sensitivity."""

    print("\n=== FINGER MOVEMENT ANALYSIS (gripper phases) ===")
    print("Finger delta = max |finger qpos change| since the previous recorded frame (rad).")

    for phase in GRIPPER_PHASES:
        if not acc['deltas'][phase]:
            continue

        deltas = np.concatenate(acc['deltas'][phase])

        if len(deltas) == 0:
            continue

        p50, p75, p90, p95, p99 = np.percentile(deltas, [50, 75, 90, 95, 99])
        print(f"[{phase.capitalize()}] frames={len(deltas)} | p50={p50:.2e} p75={p75:.2e} p90={p90:.2e} p95={p95:.2e} p99={p99:.2e}")

    candidates = np.concatenate(acc['candidate_deltas']) if acc['candidate_deltas'] else np.array([])

    print(f"\nFrames with still arm + unchanged gripper command (candidates): {len(candidates)}")
    print("How many of them would be no-ops at each finger threshold:")
    for threshold in DELTA_THRESHOLDS:
        marker = "  <-- current" if np.isclose(threshold, FINGER_TOL) else ""
        print(f"  finger_delta <= {threshold:.0e}: {int(np.sum(candidates <= threshold)):>6}{marker}")


def print_phase_profile(acc, max_index=16):
    """Finger delta as a function of the frame index inside each gripper phase."""

    print("\n=== FINGER DELTA PROFILE (by frame index inside the phase) ===")
    print("Shows where the jaws really move and where they only creep. Look for the index where the median drops.")

    for phase in GRIPPER_PHASES:
        profile = acc['profile'][phase]
        if not profile:
            continue

        print(f"\n[{phase.capitalize()}]")
        print(f"{'idx':>4} {'episodes':>9} {'median':>10} {'p10':>10} {'p90':>10} {'<=1e-3':>8} {'<=1e-2':>8}")

        for index in range(min(max_index, max(profile.keys()) + 1)):
            values = np.asarray(profile.get(index, []), dtype=float)
            if len(values) == 0:
                continue

            p10, p50, p90 = np.percentile(values, [10, 50, 90])
            print(
                f"{index:>4} {len(values):>9} {p50:>10.2e} {p10:>10.2e} {p90:>10.2e} "
                f"{percent(np.sum(values <= 1e-3), len(values)):>7.1f}% {percent(np.sum(values <= 1e-2), len(values)):>7.1f}%"
            )


def print_expectations(num_episodes, acc):
    print("\n=== HOW TO READ THE RESULT ===")
    print("- Legacy no-op = OpenVLA's criterion. It ignores the finger state, so it flags the moving-jaw frames too.")
    print("- Aware no-op  = frames that are really duplicates. With the new set_gripper() you should see:")
    print("    * ~0 per episode in every phase except Release,")
    print("    * ~1 per episode in Release (a near-duplicate of the first Release frame, same label: harmless).")
    print("- Aware no-ops in Grasp  => the finger threshold in the controller is too tight (jitter keeps frames recorded).")
    print("- Aware no-ops in other phases => real idle frames in the arm motion (e.g. controller already at the target).")

    aware = np.asarray(acc['aware_per_ep'])
    if len(aware):
        print(f"\nAware no-ops per episode: mean={aware.mean():.2f} | min={aware.min()} | max={aware.max()}")

    for phase in GRIPPER_PHASES:
        frames = np.asarray(acc['frames_per_ep'][phase])
        if len(frames):
            print(f"{phase.capitalize()} frames per episode: mean={frames.mean():.2f} | min={frames.min()} | max={frames.max()}")


def print_hdf5_tree(group, prefix=""):
    items = list(group.items())
    for index, (key, obj) in enumerate(items):
        is_last = index == len(items) - 1
        connector = "└── " if is_last else "├── "

        if isinstance(obj, h5py.Dataset):
            print(f"{prefix}{connector}{key} (Dataset: shape={obj.shape}, dtype={obj.dtype})")
        elif isinstance(obj, h5py.Group):
            print(f"{prefix}{connector}{key}/ (Group)")
            new_prefix = prefix + ("    " if is_last else "│   ")
            print_hdf5_tree(obj, new_prefix)


def main():
    # The path can be passed as the first CLI argument, otherwise it is asked.
    if len(sys.argv) > 1:
        file_path = Path(sys.argv[1])
    else:
        file_path = Path(input("Insert the absolute file path of the dataset file: "))

    if not file_path.is_file():
        raise ValueError("The inserted path is not a valid *file* path!")

    if file_path.suffix not in ['.h5', '.hdf5']:
        raise ValueError("The inserted path does not point to a valid hdf5 file!")

    with h5py.File(file_path, "r") as f:
        print(f"Inspecting file: {f.filename}")

        # Access the data root
        data_group = f["data"]

        # Read global metadata
        print("=== GLOBAL METADATA ===")
        for k, v in data_group.attrs.items():
            print(f"{k}: {v}")

        demos = list(data_group.keys())
        total_episodes = len(demos)

        print(f"\nTotal found episodes: {total_episodes}")

        if total_episodes == 0:
            return

        # Sample analysis of the first episode to understand the structure
        first_demo = data_group[demos[0]]
        print(f"\n=== SAMPLE STRUCTURE({demos[0]}) ===")
        print(f"Language instruction: {first_demo.attrs.get('language_instruction')}")
        print(f"Manipulated object: {first_demo.attrs.get('object_name')} ({first_demo.attrs.get('object_type')})")
        print(f"Total episode frames: {first_demo.attrs.get('num_samples')}")
        print_image_info(first_demo['obs'])

        # Find where the finger joint positions are stored.
        finger_key = find_finger_key(first_demo['obs'])

        if finger_key is None:
            print("\n[WARNING] No finger joint position found in obs: the finger-aware no-op count is NOT available.")
            print("Structure of the first demo, so we can pick the right key:")
            print_hdf5_tree(first_demo)
        else:
            print(f"\nFinger positions read from obs['{finger_key}'] "
                  f"(action tol={ACTION_TOL:g}, finger tol={FINGER_TOL:g})")

        rgb_keys = find_rgb_keys(first_demo['obs'])
        print(f"Image keys compared at the Grasp -> Lift boundary: {rgb_keys}")

        acc = new_accumulator()
        total_frames = 0
        lengths = []
        obj_positions = []

        # Go through all the trajectories to extract the statistics
        for demo_name in demos:
            demo = data_group[demo_name]
            analyze_demo(demo, demo['obs'], finger_key, acc, rgb_keys)

            num_samples = int(demo.attrs["num_samples"])
            obj_positions.append(demo.attrs["object_initial_position_m"])
            lengths.append(num_samples)
            total_frames += num_samples

        print("\n=== TRAJECTORIES STATISTICS ===")
        print(f"Total saved frames: {total_frames}")
        print(f"Average episode duration: {np.mean(lengths):.2f} frame")
        print(f"Shortest episode: {np.min(lengths)} frames | Longest episode: {np.max(lengths)} frames")

        print("\n=== SIMULATION STATISTICS ===")
        print(f"Average object position: {np.mean(np.asarray(obj_positions), axis=0)}")
        print(f"Max object distance from center: {np.max(np.linalg.norm(np.asarray(obj_positions), axis=1))}")

        has_aware = finger_key is not None
        legacy_total, aware_total = print_phase_table(acc, total_frames, total_episodes, has_aware)

        print(f"\nNumber of no-op frames (legacy, OpenVLA-style): {legacy_total}")
        if has_aware:
            print(f"Number of no-op frames (finger-aware):          {aware_total}")

            print_finger_analysis(acc)
            print_phase_profile(acc)
            print_expectations(total_episodes, acc)

        print_grasp_lift_report(acc, total_episodes, total_frames)


if __name__ == "__main__":
    main()