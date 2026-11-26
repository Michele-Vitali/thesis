"""
Frame selection rules applied when the HDF5 dataset is converted for training.

The raw HDF5 is never modified: the conversion script builds a keep-mask per episode and
copies only the kept frames (every per-frame array must use the SAME mask: images, actions,
states, phase ids, gripper commands, ...).

Rule 1 - drop the last Grasp frame.
    The expert records a Grasp frame only while the jaws are still moving (finger delta above
    the controller threshold). So the LAST recorded Grasp frame is, by construction, the one where
    the jaws have just reached the closed position: its image is practically identical to the first
    Lift frame, but its label is "close, arm still" instead of "close, lift". A single-frame policy
    cannot tell them apart; if it picks "arm still" at the closed state, the image never changes and
    the policy stalls forever. Dropping that frame leaves the closed-jaw state with a single label: "lift".
"""

import numpy as np

# Index of 'grasp' in ['approach', 'descend', 'grasp', 'lift', 'transport', 'lower', 'release'].
GRASP_PHASE_ID = 2


def compute_keep_mask(phase_ids, grasp_id: int = GRASP_PHASE_ID, min_grasp_frames: int = 2) -> np.ndarray:
    """
    Build the boolean keep-mask of one episode.

    Args:
        phase_ids: Per-frame phase ids of the episode, shape (n,) or (n, 1).
        grasp_id (int): The id of the Grasp phase.
        min_grasp_frames (int): The last Grasp frame is dropped only if the episode has at least
            this many Grasp frames, so the phase is never emptied.

    Returns:
        np.ndarray: Boolean mask of shape (n,). True = keep the frame.
    """

    phase_ids = np.asarray(phase_ids).reshape(-1)
    keep = np.ones(len(phase_ids), dtype=bool)

    grasp_indices = np.flatnonzero(phase_ids == grasp_id)

    if len(grasp_indices) >= min_grasp_frames:
        keep[grasp_indices[-1]] = False

    return keep