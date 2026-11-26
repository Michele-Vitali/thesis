# Import useful libraries
import inspect

import numpy as np
import scripts.expert.settings as settings
from robosuite.environments.manipulation.single_arm_env import SingleArmEnv
from scipy.spatial.transform import Rotation as R
from scripts.expert.action_utils import process_osc_action


class OSCMovementController:

    # Top-down rotation matrix.
    R_TOP_GRASP = np.array([
        [1.0,  0.0,  0.0],
        [0.0, -1.0,  0.0],
        [0.0,  0.0, -1.0],
    ])

    OSC_POSITION_OUTPUT_MAX = np.asarray(settings.osc_config["output_max"][:3], dtype=float)
    OSC_ROTATION_OUTPUT_MAX = np.asarray(settings.osc_config["output_max"][3:], dtype=float)

    # ------------------------------------------------------------------
    # Gripper tuning constants.
    # Each one can be overridden from the 'settings' file; the defaults are used otherwise.
    # ------------------------------------------------------------------

    # Max finger joint change (rad) between two steps for the jaws to be considered "not moving".
    # Tune it from the logged finger deltas (set settings.gripper_debug = True): it must sit above the
    # contact jitter and below the real closing speed.
    GRIPPER_FINGER_THRESHOLD = float(getattr(settings, "gripper_finger_threshold", 1e-2))

    # Finger joint |qpos| above which the gripper is considered fully open.
    GRIPPER_OPEN_QPOS_THRESHOLD = float(getattr(settings, "gripper_open_qpos_threshold", 0.5236))

    # Consecutive steps needed to confirm a grasp / a release / a generic "fingers settled".
    GRASP_STABLE_STEPS = int(getattr(settings, "gripper_grasp_stable_steps", 5))
    RELEASE_STABLE_STEPS = int(getattr(settings, "gripper_release_stable_steps", 7))
    FINGER_SETTLE_STEPS = int(getattr(settings, "gripper_finger_settle_steps", 3))

    # Settled (identical) frames still recorded after the jaws stopped, when OPENING.
    # Keeping 1 teaches the policy to stay still once the task is done. Closing never keeps any,
    # because a settled closed-jaw frame is indistinguishable from the first Lift frame.
    GRIPPER_RELEASE_SETTLED_FRAMES = int(getattr(settings, "gripper_release_settled_frames", 1))

    # Print one line per gripper step (finger delta, no-op flag, recorded flag).
    GRIPPER_DEBUG = bool(getattr(settings, "gripper_debug", False))

    # ------------------------------------------------------------------
    # Grasp orientation tuning.
    # A parallel-jaw gripper has a 180 degree symmetry. Use 90 only for a cube.
    # ------------------------------------------------------------------
    GRASP_YAW_SYMMETRY_DEG = float(getattr(settings, "grasp_yaw_symmetry_deg", 180.0))

    # Extra yaw (deg) added to the object yaw. Set it to 90 if the jaws end up closing across the
    # LONG side of the box instead of the short one.
    GRASP_YAW_OFFSET_DEG = float(getattr(settings, "grasp_yaw_offset_deg", 0.0))

    # Used only if the real joint ranges cannot be read from the simulation.
    FALLBACK_JOINT_LIMITS = [2.96, 1.91, 2.0, 2.95, 2.0, 2.96]

    def __init__(self, env: SingleArmEnv, gripper_state: float = 1.0, recorder = None):
        """Initalizes an OSCMovementController.

        Args:
            env (SingleArmEnv): The simulation environment.
            gripper_state (float, optional): The initial gripper state. Defaults to 1.0.
            recorder (_type_, optional): The HDF5 recorder used to record the episodes. Defaults to None.
        """

        self.env = env
        self.gripper_state = gripper_state

        # Optional HDF5 dataset recorder.
        self.recorder = recorder

        # Check once whether this robosuite version supports _get_observations(force_update=...).
        self._obs_supports_force_update = "force_update" in inspect.signature(self.env._get_observations).parameters

        # The normalized actions are scaled with the OSC output_max: it MUST match the env's controller.
        self._check_osc_scaling()

        # Per-episode state (perturbation + done flag).
        self.reset_episode()

    def reset_episode(self):
        """
        Reset every per-episode state.

        Called by __init__. If the same controller instance is reused across episodes,
        call this at the beginning of each new episode so the perturbation is drawn again.
        """

        self.perturbation_episode = bool(settings.perturbation_enabled) and np.random.random() < settings.perturbation_episode_prob

        self._perturbation_noise = None
        self._perturbation_steps_remaining = 0
        self._perturbation_phases_used = set()

        self.episode_done = False

    def _check_osc_scaling(self):
        """Verify that the output_max used to normalize the actions matches the env's real OSC controller."""

        try:
            controller = self.env.robots[0].controller
            output_max = np.asarray(controller.output_max, dtype=float).ravel()
        except Exception:
            print("[WARNING] Could not read the controller's output_max: OSC scaling was NOT verified.")
            return

        expected = np.concatenate([self.OSC_POSITION_OUTPUT_MAX, self.OSC_ROTATION_OUTPUT_MAX])

        if output_max.shape == expected.shape and not np.allclose(output_max, expected):
            raise RuntimeError(
                f"OSC output_max mismatch! settings -> {expected}, env controller -> {output_max}. "
                f"Every normalized action would be scaled wrongly."
            )

    def _get_observation(self, force_update: bool = False) -> dict:
        """Get the env observation, forcing the update only if the robosuite version supports it."""

        if force_update and self._obs_supports_force_update:
            return self.env._get_observations(force_update=True)

        return self.env._get_observations()

    @staticmethod
    def _random_unit_vector(size: int) -> np.ndarray:
        """Generate a random unit vector."""
        vector = np.random.normal(size=size)
        norm = np.linalg.norm(vector)

        if norm < 1e-8:
            return np.zeros(size, dtype=float)

        return vector / norm

    def _apply_action_perturbation(self, raw_action: np.ndarray, clean_action: np.ndarray, phase: str, target_distance: float, record: bool) -> np.ndarray:
        """
        Apply a correlated perturbation to the executed action.

        The clean Expert action is never modified.

        Perturbations are allowed only during the phases listed in the settings, only when the EEF is
        sufficiently far from the target and only while recording.

        The noise is added to the RAW (unprocessed) action, which is then processed exactly once
        by process_osc_action: the perturbed path and the clean path go through the same pipeline.

        Args:
            raw_action (np.ndarray): The action before process_osc_action.
            clean_action (np.ndarray): process_osc_action(raw_action), i.e. the label of the Expert.
            phase (str): The current phase.
            target_distance (float): The current distance to the target in meters.
            record (bool): Whether the step is being recorded.

        Returns:
            np.ndarray: The action to execute.
        """

        clean_action = np.asarray(clean_action, dtype=float).copy()

        # No perturbation outside dataset collection.
        if not self.perturbation_episode or not record:
            return clean_action

        # Restrict perturbations to safe phases.
        if phase not in settings.perturbation_allowed_phases:
            self._perturbation_noise = None
            self._perturbation_steps_remaining = 0
            return clean_action

        # Avoid perturbations close to the target.
        if target_distance <= settings.perturbation_min_target_distance:
            self._perturbation_noise = None
            self._perturbation_steps_remaining = 0
            return clean_action

        # Start at most one burst per eligible phase.
        if self._perturbation_steps_remaining == 0:

            if phase in self._perturbation_phases_used:
                return clean_action

            # Mark the phase as considered, even if no burst is started.
            self._perturbation_phases_used.add(phase)

            if np.random.random() >= settings.perturbation_phase_probability:
                return clean_action

            noise = np.zeros(self.env.action_dim, dtype=float)

            # Translation noise: random direction, maximum settings.perturbation_max_position_m.
            position_direction = self._random_unit_vector(3)

            position_magnitude = np.random.uniform(0.5, 1.0) * settings.perturbation_max_position_m

            noise[:3] = (position_direction * position_magnitude / self.OSC_POSITION_OUTPUT_MAX)

            # Rotation noise: random axis, maximum settings.perturbation_max_rotation_deg.
            rotation_direction = self._random_unit_vector(3)

            rotation_magnitude = np.random.uniform(0.5, 1.0) * np.radians(settings.perturbation_max_rotation_deg)

            noise[3:6] = (rotation_direction * rotation_magnitude / self.OSC_ROTATION_OUTPUT_MAX)

            # Gripper is NEVER perturbed.
            noise[6:] = 0.0

            self._perturbation_noise = noise

            self._perturbation_steps_remaining = np.random.randint(settings.perturbation_burst_min_steps, settings.perturbation_burst_max_steps + 1)

            print(f"[PERTURBATION] Starting burst | phase={phase} | steps={self._perturbation_steps_remaining} | noise={np.round(noise[:6], 3)}")

        # Apply the same noise vector throughout the burst.
        executed_raw_action = np.asarray(raw_action, dtype=float).copy()
        executed_raw_action[:6] += self._perturbation_noise[:6]

        self._perturbation_steps_remaining -= 1

        # Apply the same action limits used by the normal pipeline (exactly once).
        return process_osc_action(executed_raw_action)

    def _get_eef_pose(self, observation: dict | None = None) -> tuple[np.ndarray, R]:
        """
        Retrieve the current EEF Cartesian position and orientation.

        Args:
            observation (dict, optional): The already existing robosuite's current observation.

        Returns:
            tuple[np.ndarray, R]: A tuple containing the eef's position array [x, y, z] and the corresponding Scipy Rotation to the eef's rotation. 
        """

        # To get the eef_pos we must ensure we have a valid observation
        if observation is None:
            observation = (self.env._get_observations())

        # Copy the current eef_pos
        eef_pos = observation["robot0_eef_pos"].copy()

        # Robosuite observations expose the EEF quaternion as [x, y, z, w], which is
        # also Scipy's default (scalar-last) convention: no conversion is needed.
        eef_rotation = R.from_quat(observation["robot0_eef_quat"])

        return (eef_pos, eef_rotation)

    def _step(self, action: np.ndarray, observation: dict | None = None, record: bool = True, record_action: np.ndarray | None = None) -> tuple[dict, float, bool, dict]:
        """
        Execute one robosuite control step.

        When an HDF5 recorder is attached, observation_t and action_t are stored immediately before executing action_t.

        Args:
            action (np.ndarray): The action we should execute.
            observation (dict, optional): The current observations retrieved from the environment. Defaults to None.
            record (bool, optional): Whether we should record the episode or not. Defaults to True.
            record_action (np.ndarray, optional): The action to store as the label, if different from the executed one. Defaults to None.
        
        Returns:
            tuple[dict, float, bool, dict]: The environment's step results:
                - (dict): An ordered dict that contains information about the environment.
                - (float): The granted reward from the RL algorithm.
                - (bool): Whether the current episode was completed or not.
                - (dict): Misc information.
        """

        # If the recording is enabled and a recorder was initialized...
        if record and self.recorder is not None:
            # Record the frame.
            if record_action is None:
                record_action = action

            self.recorder.record_frame(self.env, record_action, observation, action)

        # Execute the action and store the result in a 4-tuple variable 
        result = self.env.step(action)

        # Every step (recorded or not) consumes the env horizon: warn when it is over.
        if len(result) > 2 and result[2] and not self.episode_done:
            self.episode_done = True
            print("[WARNING] The env reported done (horizon reached): the next env.step will fail.")

        # If we initialized the env with a renderer we render the action...
        if self.env.has_renderer:
            self.env.render()

        return result

    def _get_top_down_rotation(self, object_quat: np.ndarray = None) -> R:
        """
        Build the best rotation we must carry on to achieve the final desired top-down rotation.

        The object quaternion comes from MuJoCo and therefore follows the [w, x, y, z] convention!

        Note: Only the object's yaw is preserved. Roll and pitch are discarded so that the gripper remains perpendicular to the table.

        The candidates are spaced by GRASP_YAW_SYMMETRY_DEG (180 degrees for a parallel-jaw gripper,
        90 only for a cube) and shifted by GRASP_YAW_OFFSET_DEG. The closest one to the current EEF rotation is chosen.

        Args:
            object_quat (np.ndarray, optional): The object's quaternion. Defaults to None.
        
        Returns:
            R: The Scipy Rotation corresponding to the needed rotation that the eef should carry out to achieve the top-down pose.
        """
        
        if object_quat is not None:
            # Convert the object quaternion to a np.ndarray
            object_quat = np.asarray(object_quat, dtype=float)

            # MuJoCo quaternion convention: [w, x, y, z]
            object_rotation = R.from_quat(object_quat, scalar_first=True)

            # Convert the rotation to a rotation matrix
            object_matrix = object_rotation.as_matrix()
        else:
            # If no quaternion was passed, then we define the rotation matrix as the identity matrix (basically no rotation)
            object_matrix = np.array([
                [1.0, 0.0, 0.0],
                [0.0 ,1.0, 0.0],
                [0.0, 0.0, 1.0]
                ])

        # Extract the object yaw...
        object_yaw = np.arctan2(object_matrix[1, 0], object_matrix[0, 0])

        # Get the current eef rotation
        _, current_rotation = self._get_eef_pose()

        symmetry = np.radians(self.GRASP_YAW_SYMMETRY_DEG)
        offset = np.radians(self.GRASP_YAW_OFFSET_DEG)
        num_candidates = max(1, int(round(2.0 * np.pi / symmetry)))

        candidate_rotations = []

        for k in range(num_candidates):

            candidate_yaw = object_yaw + offset + k * symmetry

            # Convert the candidate yaw to a rotation matrix
            cos_yaw = np.cos(candidate_yaw)
            sin_yaw = np.sin(candidate_yaw)

            yaw_rotation = np.array([
                [cos_yaw, -sin_yaw, 0.0],
                [sin_yaw,  cos_yaw, 0.0],
                [0.0,      0.0,     1.0],
            ])

            # Compute the needed candidate rotation to achieve a top-down pose
            candidate_rotation = R.from_matrix(yaw_rotation @ self.R_TOP_GRASP)

            # Compute the magnitude of the distance between the current rotation and the candidate rotation
            rotation_distance = (candidate_rotation * current_rotation.inv()).magnitude()

            # Add the rotation distance and the candidate rotation to the candidates
            candidate_rotations.append((rotation_distance, candidate_rotation))

        # Sort the candidates list by the first element of each candidate tuple (meaning sort by the distance magnitude)
        candidate_rotations.sort(key=lambda candidate: candidate[0])

        # Return the candidate rotation of the first sorted candidate!
        return candidate_rotations[0][1]

    def _build_osc_action(self, position_error: np.ndarray, rotation_error: np.ndarray, position_gain: float | None = None, rotation_gain: float | None = None,
                          max_position_action: float | None = None, max_rotation_action: float | None = None) -> np.ndarray:
        """
        Convert Cartesian position / orientation errors into normalized OSC_POSE actions.

        The OSC controller receives normalized actions in the [-1, +1] range.

        With the current configuration used:
            +/- 1.0 translation -> +/- 0.05 m
            +/- 1.0 rotation    -> +/- 0.5 rad

        The normalized commands are limited by SCALING the whole vector (not by clipping each axis),
        so a saturated command keeps pointing toward the target.

        The proportional gains also make the commanded movement progressively smaller as the EEF approaches the target, reducing overshoot.

        Args:
            position_error (np.ndarray): The current position error between the eef position and the target position.
            rotation_error (np.ndarray): The current rotation error between the eff rotation and the target rotation.
            position_gain (float, optional): The gain used for the translation movements. Defaults to settings.gains['position']['lift'].
            rotation_gain (float, optional): The gain used for the rotation movements. Defaults to settings.gains['rotation']['align'].
            max_position_action (float, optional): The maximum normalized translational action on any axis. Defaults to settings.max_position_action.
            max_rotation_action (float, optional): The maximum normalized rotational action on any axis. Defaults to settings.max_rotation_action.

        Returns:
            np.ndarray: The built osc action.
        """

        # Resolve the defaults at call time (not at import time).
        if position_gain is None:
            position_gain = settings.gains['position']['lift']
        if rotation_gain is None:
            rotation_gain = settings.gains['rotation']['align']
        if max_position_action is None:
            max_position_action = settings.max_position_action
        if max_rotation_action is None:
            max_rotation_action = settings.max_rotation_action

        # Initialized a "blank" action
        action = np.zeros(self.env.action_dim, dtype=float)

        # Position: metres to move this step.
        dist = float(np.linalg.norm(position_error))
        if dist > 1e-9:
            step = min(max(position_gain * dist, settings.min_pos_step), dist)
            action[0:3] = position_error / dist * step / self.OSC_POSITION_OUTPUT_MAX

        # Rotation: radians to rotate this step, based on the ROTATION error.
        angle = float(np.linalg.norm(rotation_error))
        if angle > 1e-9:
            rstep = min(max(rotation_gain * angle, np.radians(settings.min_rot_step_deg)), angle)
            action[3:6] = rotation_error / angle * rstep / self.OSC_ROTATION_OUTPUT_MAX

        # Limit the normalized actions by scaling the vector: the direction is preserved.
        peak_position = float(np.max(np.abs(action[0:3])))
        if peak_position > max_position_action:
            action[0:3] *= max_position_action / peak_position

        peak_rotation = float(np.max(np.abs(action[3:6])))
        if peak_rotation > max_rotation_action:
            action[3:6] *= max_rotation_action / peak_rotation

        # Guard against this class of bug coming back
        assert np.linalg.norm(action[3:6] * self.OSC_ROTATION_OUTPUT_MAX) <= angle + 1e-9

        # Hold the current gripper state.
        action[6] = self.gripper_state  

        return action

    def _report_joint_limits(self, margin: float = 0.01):
        """Debug: print the joint positions and warn about the joints close to their limits."""

        robot = self.env.robots[0]
        joint_positions = np.asarray(robot._joint_positions, dtype=float)

        # Prefer the real joint ranges of the model; fall back to the hardcoded ones.
        try:
            limits = np.asarray(self.env.sim.model.jnt_range[robot._ref_joint_indexes], dtype=float)
            if limits.shape != (len(joint_positions), 2):
                raise ValueError("Unexpected joint range shape")
        except Exception:
            limits = np.array([[-limit, limit] for limit in self.FALLBACK_JOINT_LIMITS], dtype=float)

        with np.printoptions(suppress=True):
            print(f"Joint positions: {joint_positions}")

        for i, joint_pos in enumerate(joint_positions):
            lower, upper = limits[i]
            if joint_pos < lower + margin or joint_pos > upper - margin:
                print(f"Joint [{i + 1}]: Reached its limit! Limits: [{lower:.3f}, {upper:.3f}], Joint Position: {joint_pos:.3f}")

    def _report_failed_move(self, target_pos: np.ndarray, target_rotation: R, position_tolerance: float, rotation_tolerance_deg: float):
        """Debug: print why move_eef_to_pose did not reach the target."""

        print("OSC target NOT reached!")

        # Grab the actual observation, then the current position and rotation...
        observation = self.env._get_observations()
        current_pos, current_rotation = self._get_eef_pose(observation)

        # Compute the last position and rotation errors
        position_error = (target_pos - current_pos)

        delta_rotation = (target_rotation * current_rotation.inv())
        rotation_error_deg = np.degrees(delta_rotation.magnitude())

        with np.printoptions(suppress=True):
            print(f"Final position: {current_pos}, Desired position: {target_pos}")
            print(f"Final position error: {np.linalg.norm(position_error) * 1000:.2f} mm")
            print(f"Final rotation error: {rotation_error_deg:.2f} deg")

        self._report_joint_limits()

        position_ok = np.linalg.norm(position_error) < position_tolerance
        rotation_ok = rotation_error_deg < rotation_tolerance_deg

        print(f"Position OK: {position_ok} (tol={position_tolerance * 1000:.2f} mm)")
        print(f"Rotation OK: {rotation_ok} (tol={rotation_tolerance_deg:.2f} deg)")

    def move_eef_to_pose(self, target_pos: np.ndarray, target_rotation: R, max_steps: int = 500, position_tolerance: float | None = None,
        rotation_tolerance_deg: float | None = None, position_gain: float | None = None, rotation_gain: float | None = None,
        payload_compensation: bool = False, record: bool = True) -> tuple[bool, int]:
        """
        Closed-loop Cartesian motion using OSC_POSE.
        Every executed OSC action is optionally recorded as an HDF5 frame.

        Every None argument is resolved at call time from the 'settings' file
        (tolerances -> phase_tolerances['approach'], gains -> position 'lift' / rotation 'align').

        Args:
            target_pos (np.ndarray): Desired EEF world position.
            target_rotation (R): Desired EEF world orientation.
            max_steps (int, optional): Maximum number of controller actions. Defaults to 500.
            position_tolerance (float, optional): Allowed Cartesian position error in meters.
            rotation_tolerance_deg (float, optional): Allowed orientation error in degrees.
            position_gain (float, optional): The gain used for the translation movements.
            rotation_gain (float, optional): The gain used for the rotation movements.
            payload_compensation (bool, optional): Whether the function should also use the payload compensation feature to compensate inertia. Defaults to False.
            record (bool, optional): Whether we should record the episode or not. Defaults to True.

        Returns:
            tuple[bool, int]: A tuple containing a boolean that indicates whether the desired pose was reached or not, and an integer indicating the number of steps that were carried out.
        """

        # Resolve the defaults at call time (not at import time).
        if position_tolerance is None:
            position_tolerance = settings.phase_tolerances['approach'][0]
        if rotation_tolerance_deg is None:
            rotation_tolerance_deg = settings.phase_tolerances['approach'][1]
        if position_gain is None:
            position_gain = settings.gains['position']['lift']
        if rotation_gain is None:
            rotation_gain = settings.gains['rotation']['align']

        # Convert the target position to a np.ndarray and copy it.
        target_pos = np.asarray(target_pos, dtype=float).copy()

        # Integral component variables. dt is the real control period of the env.
        dt = 1.0 / float(getattr(self.env, "control_freq", settings.dataset_fps))
        integral_z = 0.0

        for step in range(max_steps):
            # On the first step we force the update (this fixes the error of the first frame having not randomized features yet!)
            observation = self._get_observation(force_update=(step == 0))

            # Grab the current position and rotation of our eef.
            current_pos, current_rotation = self._get_eef_pose(observation)

            # Compute the current position error and its euclidean norm.
            position_error = (target_pos - current_pos)

            # Compute the error solely on the Z-axis.
            z_error = float(position_error[2])

            # Compute the needed delta rotation to get closer to the goal rotation... 
            delta_rotation = (target_rotation * current_rotation.inv())

            # As for the position we compute the current rotation error and its norm in degrees (for better readability)
            rotation_error = (delta_rotation.as_rotvec())
            rotation_error_deg = np.degrees(np.linalg.norm(rotation_error))

            position_error_norm = np.linalg.norm(position_error)

            # Check if we reached the target position and rotation...
            if position_error_norm < position_tolerance and rotation_error_deg < rotation_tolerance_deg:
                # If yes we return as we finished our goal.
                return (True, step)

            # If we did not reach the target position/rotation, we compute the next action...
            action = self._build_osc_action(position_error, rotation_error, position_gain, rotation_gain)

            # Actual integral Z component's code.
            if payload_compensation:
                if abs(z_error) > settings.z_integral_deadband:
                    # Accumulate the Z integral, then clip it so the limit is never exceeded.
                    integral_z += z_error * dt
                    integral_z = float(np.clip(integral_z, -settings.z_integral_limit, +settings.z_integral_limit))

                # Integral Z action
                integral_action_z = settings.z_integral_gain * integral_z / self.OSC_POSITION_OUTPUT_MAX[2]
                integral_action_z = float(np.clip(integral_action_z, -settings.z_integral_action_limit, +settings.z_integral_action_limit))

                # Add the integral Z action to the normal Z action 
                action[2] += integral_action_z
                # NOTE: the final clipping of the action is delegated to process_osc_action

            clean_action = process_osc_action(action)

            current_phase = self.recorder.phase if self.recorder is not None else None

            # The perturbation is built from the raw action and processed once, like the clean one.
            executed_action = self._apply_action_perturbation(action, clean_action, current_phase, position_error_norm, record)

            self._step(executed_action, observation, record, clean_action)

        # If we arrive here it means we did not reach the target in max_steps => We are sure to have failed!
        self._report_failed_move(target_pos, target_rotation, position_tolerance, rotation_tolerance_deg)

        return (False, max_steps)
    
    def move_robot_to_position(self, pos: np.ndarray, quat: np.ndarray = None, max_steps: int = 400, position_tolerance: float | None = None, rotation_tolerance_deg: float | None = None, 
                               position_gain: float | None = None, rotation_gain: float | None = None, payload_compensation: bool = False, record: bool = True) -> tuple[bool, int]:
        """
        Move the EEF directly to the Cartesian pose corresponding to the passed position.

        The target orientation is a top-down one whose yaw follows the object's yaw (see _get_top_down_rotation).

        Every None argument is resolved at call time from the 'settings' file
        (tolerances -> phase_tolerances['approach'], gains -> position 'lift' / rotation 'align').
        Pass the phase-specific tolerances and gains explicitly when you need them.

        Args:
            pos (np.ndarray): The position we want to reach.
            quat (np.ndarray, optional): The OBJECT's quaternion in MuJoCo's [w, x, y, z] convention (NOT a target orientation): only its yaw is used. Defaults to None (no yaw).
            max_steps (int, optional): The maximum number of steps our algorithm should take. Defaults to 400.
            position_tolerance (float, optional): The maximum allowed position tolerance in our translational movements.
            rotation_tolerance_deg (float, optional): The maximum allowed rotation tolerance in degrees in our rotational movements.
            position_gain (float, optional): The gain used for the translation movements.
            rotation_gain (float, optional): The gain used for the rotation movements.
            payload_compensation (bool, optional): Whether we should also use the integral action to compensate the inertia. Defaults to False.
            record (bool, optional): Whether we should record the episode or not. Defaults to True.

        Returns:
            tuple[bool, int]: A tuple containing a boolean that indicates whether the desired position and rotation were reached, and an int indicating the number of total steps were carried out.

        """

        # Ensure the position in a np array.
        pos = np.asarray(pos, dtype=float).copy()

        # Compute the target position and rotation.
        target_eef_pos = pos + np.asarray(settings.safe_offset_gripper, dtype=float)
        target_rotation = self._get_top_down_rotation(quat)

        # Return the tuple that we receive from the move_eef_to_pose function!
        return self.move_eef_to_pose(target_pos=target_eef_pos, target_rotation=target_rotation, max_steps=max_steps, position_tolerance=position_tolerance, rotation_tolerance_deg=rotation_tolerance_deg, position_gain=position_gain, rotation_gain=rotation_gain, payload_compensation=payload_compensation, record=record)

    
    @staticmethod
    def is_noop(action: np.ndarray, previous_action: np.ndarray | None, finger_delta: float | None, action_threshold: float = 1e-4, finger_threshold: float = 1e-4) -> bool:
        """
        Return True only when:
        - the arm action is effectively zero;
        - the gripper command has not changed;
        - the gripper fingers are no longer moving.

        This prevents valid gripper transitions from being discarded.

        Note: finger_delta is the finger movement of the PREVIOUS step, i.e. how much the fingers
        changed between the previous observation and the current one. If they did not move, the current
        observation is a duplicate of the previous one.
        """

        if previous_action is None or finger_delta is None:
            return False

        action = np.asarray(action, dtype=float)
        previous_action = np.asarray(previous_action, dtype=float)

        arm_is_idle = np.all(np.abs(action[:6]) <= action_threshold)

        gripper_command_unchanged = abs(action[-1] - previous_action[-1]) <= action_threshold

        fingers_are_idle = finger_delta <= finger_threshold

        return bool(arm_is_idle and gripper_command_unchanged and fingers_are_idle)


    def set_gripper(self, target: float, max_steps: int = 50, record: bool = False, obj = None) -> tuple[bool, int]:
        if not 0.0 <= target <= 1.0:
            raise ValueError(f"Invalid gripper target! Must be in [0, 1], got {target}")

        closing = (target == 0)
        opening = (target == 1)

        # Remember the target for next OSC movements.
        self.gripper_state = float(target)

        robot = self.env.robots[0]
        gripper = robot.gripper
        finger_indices = robot._ref_gripper_joint_pos_indexes

        # Number of transition frames to record when closing, and settled frames when opening.
        frames_to_keep = 2

        # Previous action and finger movement (None until the first step is executed).
        previous_action = None
        previous_finger_delta = None

        stable_steps = 0
        settled_frames_kept = 0
        recorded_steps = 0
        skipped_steps = 0
        steps = 0
        success = False

        for steps in range(1, max_steps + 1):

            raw_action = np.zeros(self.env.action_dim, dtype=float)
            raw_action[-1] = self.gripper_state

            actual_action = process_osc_action(raw_action)

            # Grab the current observation.
            observation = self.env._get_observations()

            qpos_before = np.asarray(self.env.sim.data.qpos[finger_indices]).copy()

            # A no-op frame is a duplicate of the previous one: skip it (only the arm AND the jaws idle count).
            noop = self.is_noop(actual_action, previous_action, previous_finger_delta, finger_threshold=self.GRIPPER_FINGER_THRESHOLD)

            record_this_step = record

            if record:
                if closing:
                    # Save only the first 2 transition frames (open -> closing), skip the static ones.
                    record_this_step = recorded_steps < frames_to_keep
                elif opening:
                    record_this_step = recorded_steps < frames_to_keep
                else:
                    record_this_step = not noop

            if record_this_step:
                recorded_steps += 1
            elif record:
                skipped_steps += 1

            # Execute the step and eventually record it.
            #if record_this_step:
                #print(f"Step recorded: {steps}")
            self._step(action=actual_action, observation=observation, record=record_this_step)

            qpos_after = np.asarray(self.env.sim.data.qpos[finger_indices]).copy()

            finger_delta = float(np.max(np.abs(qpos_after - qpos_before)))

            #if self.GRIPPER_DEBUG:
                #print(f"[GRIPPER] step={steps} | finger_delta={finger_delta:.6f} | noop={noop} | recorded={record_this_step}")

            # Check the termination condition.
            if obj is not None and closing:
                is_grasped = self.env._check_grasp(gripper=gripper, object_geoms=obj)

                stable_steps = stable_steps + 1 if is_grasped else 0
                finished = stable_steps >= self.GRASP_STABLE_STEPS

            elif obj is not None and opening:
                is_grasped = self.env._check_grasp(gripper=gripper, object_geoms=obj)
                is_open = bool(np.all(np.abs(qpos_after) > self.GRIPPER_OPEN_QPOS_THRESHOLD))

                stable_steps = stable_steps + 1 if (not is_grasped and is_open) else 0
                finished = stable_steps >= self.RELEASE_STABLE_STEPS

            else:
                # Nothing to check against: we are done when the fingers stopped moving.
                stable_steps = stable_steps + 1 if finger_delta <= self.GRIPPER_FINGER_THRESHOLD else 0
                finished = stable_steps >= self.FINGER_SETTLE_STEPS

            if finished:
                success = True
                break

            previous_action = actual_action.copy()
            previous_finger_delta = finger_delta

        #print(
         #   f"[GRIPPER] target={target} | success={success} | steps={steps} | "
          #  f"recorded={recorded_steps} | skipped={skipped_steps}"
        #)

        return (success, steps)