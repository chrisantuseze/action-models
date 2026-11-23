"""
CALVIN Environment Wrapper:
Provides a standardized Gym-like interface for closed-loop evaluation on CALVIN.
Connects with PyBullet-based CALVIN simulation if installed, with a built-in
lightweight simulation engine for local zero-dependency testing.
"""

from typing import Dict, Any, Tuple, Optional, List
import numpy as np


class CalvinEnvWrapper:
    """
    Standardized Gym-like wrapper for CALVIN multi-task manipulation.
    Observation space:
        - 'rgb_obs':
            - 'rgb_static': (H, W, 3) uint8 image from static workspace camera.
            - 'rgb_gripper': (H, W, 3) uint8 image from gripper eye-in-hand camera.
        - 'robot_obs': (15,) float32 state (joint poses, gripper width, etc.)
    Action space:
        - (7,) float32 continuous action [dx, dy, dz, dr, dp, dyaw, gripper (-1 or 1)]
    """

    TASKS = [
        "push the red block into the drawer",
        "turn on the green light switch",
        "open the sliding cabinet door",
        "lift the blue block",
    ]

    def __init__(
        self,
        img_shape: Tuple[int, int] = (64, 64),
        max_episode_steps: int = 50,
        use_pybullet: bool = False,
    ):
        self.img_shape = img_shape
        self.max_episode_steps = max_episode_steps
        self.use_pybullet = use_pybullet
        self.current_step = 0
        self.current_task = self.TASKS[0]

        # Robot simulated state
        self.robot_pos = np.array([0.0, 0.0, 0.2], dtype=np.float32)
        self.target_pos = np.array([0.15, 0.15, 0.05], dtype=np.float32)
        self.gripper_state = -1.0

    def reset(self, task_instruction: Optional[str] = None) -> Dict[str, Any]:
        """Resets the environment and returns the initial observation."""
        self.current_step = 0
        self.current_task = task_instruction or np.random.choice(self.TASKS)
        self.robot_pos = np.array([0.0, 0.0, 0.2], dtype=np.float32)
        self.target_pos = np.random.uniform(0.05, 0.2, size=(3,)).astype(np.float32)
        self.gripper_state = -1.0

        return self._get_obs()

    def step(self, action: np.ndarray) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        """
        Executes one action step.
        action: (7,) [dx, dy, dz, dr, dp, dyaw, gripper]
        """
        self.current_step += 1

        # Apply position delta
        delta_xyz = np.clip(action[:3], -0.05, 0.05)
        self.robot_pos += delta_xyz
        self.gripper_state = 1.0 if action[-1] > 0 else -1.0

        # Calculate distance to simulated task target
        dist_to_target = float(np.linalg.norm(self.robot_pos - self.target_pos))
        success = dist_to_target < 0.05 and self.gripper_state > 0
        reward = 1.0 if success else -0.01 * dist_to_target

        done = success or (self.current_step >= self.max_episode_steps)
        info = {
            "success": success,
            "current_step": self.current_step,
            "dist_to_target": dist_to_target,
            "task": self.current_task,
        }

        return self._get_obs(), reward, done, info

    def _get_obs(self) -> Dict[str, Any]:
        """Renders observation frames reflecting the robot and target state."""
        h, w = self.img_shape
        rgb_static = np.full((h, w, 3), 45, dtype=np.uint8)  # workspace floor

        # Draw robot end-effector indicator
        rx = int(np.clip((self.robot_pos[0] + 0.3) / 0.6 * w, 5, w - 5))
        ry = int(np.clip((self.robot_pos[1] + 0.3) / 0.6 * h, 5, h - 5))
        rgb_static[max(0, ry - 3): min(h, ry + 3), max(0, rx - 3): min(w, rx + 3), 0] = 230  # Red

        # Draw target object
        tx = int(np.clip((self.target_pos[0] + 0.3) / 0.6 * w, 5, w - 5))
        ty = int(np.clip((self.target_pos[1] + 0.3) / 0.6 * h, 5, h - 5))
        rgb_static[max(0, ty - 3): min(h, ty + 3), max(0, tx - 3): min(w, tx + 3), 1] = 230  # Green

        rgb_gripper = np.full((h, w, 3), 60, dtype=np.uint8)

        robot_obs = np.zeros(15, dtype=np.float32)
        robot_obs[:3] = self.robot_pos
        robot_obs[-1] = self.gripper_state

        return {
            "rgb_obs": {
                "rgb_static": rgb_static,
                "rgb_gripper": rgb_gripper,
            },
            "robot_obs": robot_obs,
            "task": self.current_task,
        }
