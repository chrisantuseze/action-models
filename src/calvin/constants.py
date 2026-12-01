"""Constants shared by every stage of the CALVIN pipeline (data conversion, training, evaluation)."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CALVIN_ROOT = REPO_ROOT / "external" / "calvin"
CALVIN_CONF_DIR = CALVIN_ROOT / "calvin_models" / "conf"
TASKS_CONFIG = CALVIN_CONF_DIR / "callbacks" / "rollout" / "tasks" / "new_playtable_tasks.yaml"
VAL_ANNOTATIONS = CALVIN_CONF_DIR / "annotations" / "new_playtable_validation.yaml"

# Official multistep protocol (Mees et al., 2022): 1000 chains of 5 subtasks, 360 steps per subtask.
NUM_SEQUENCES = 1000
SEQUENCE_LENGTH = 5
EP_LEN = 360

# Relative action: [dx, dy, dz, droll, dpitch, dyaw] scaled to [-1, 1], plus gripper in {-1 (close), 1 (open)}.
ACTION_DIM = 7

# robot_obs layout: tcp_pos(3), tcp_orn euler(3), gripper_opening_width(1), arm_joint_states(7), gripper_action(1).
ROBOT_OBS_DIM = 15

STATIC_CAM = "rgb_static"  # 200x200 third-person view
GRIPPER_CAM = "rgb_gripper"  # 84x84 wrist view

# Observation space passed to calvin_env.get_env; drops depth and tactile cameras (and therefore `tacto`).
OBS_SPACE = {
    "rgb_obs": [STATIC_CAM, GRIPPER_CAM],
    "depth_obs": [],
    "state_obs": ["robot_obs"],
    "actions": ["rel_actions"],
    "language": ["language"],
}
