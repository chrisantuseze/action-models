"""
Benchmark Runner:
Executes closed-loop evaluation rollouts for policies (pi0.5, GR-1, and Synergy Ranker),
measuring success rate, episode length, and action statistics.
"""

from typing import Dict, Any, List, Optional
import numpy as np
from ..envs.calvin_env import CalvinEnvWrapper


class BenchmarkRunner:
    """
    Standardized benchmark evaluation harness for closed-loop manipulation.
    """

    def __init__(self, env: CalvinEnvWrapper):
        self.env = env

    def evaluate_policy(
        self,
        policy: Any,
        policy_name: str,
        num_episodes: int = 10,
        goal_obs: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Runs evaluation rollouts and computes aggregate metrics.

        Args:
            policy: Pi05Policy, GR1WorldActionModel, or ImaginationRanker instance.
            policy_name: Label for logging ('pi0.5', 'gr-1', 'synergy').
            num_episodes: Number of evaluation episodes to execute.
            goal_obs: Target visual observation (optional, used by synergy ranker).

        Returns:
            Dictionary containing success rate, mean steps, and task breakdowns.
        """
        successes = []
        episode_lengths = []
        task_results: Dict[str, List[bool]] = {}

        for ep_idx in range(num_episodes):
            obs = self.env.reset()
            task = obs["task"]
            done = False
            step_count = 0
            ep_success = False

            # Action chunk queue for chunk-based policies (e.g. pi0.5)
            action_queue: List[np.ndarray] = []

            while not done:
                step_count += 1
                current_img = obs["rgb_obs"]["rgb_static"]

                # Step 1: Select next control action
                if hasattr(policy, "select_action_chunk"):
                    # Synergy ImaginationRanker
                    target_goal = goal_obs if goal_obs is not None else current_img
                    if not action_queue:
                        chunk, _ = policy.select_action_chunk(
                            current_obs=current_img,
                            instruction=task,
                            goal_obs=target_goal,
                        )
                        action_queue.extend(list(chunk))
                    action = action_queue.pop(0)

                elif hasattr(policy, "sample_action_chunks"):
                    # pi0.5 Flow Matching Policy (chunking)
                    if not action_queue:
                        chunks = policy.sample_action_chunks(
                            observation=current_img,
                            instruction=task,
                            num_candidates=1,
                        )
                        action_queue.extend(list(chunks[0]))
                    action = action_queue.pop(0)

                elif hasattr(policy, "predict_step"):
                    # GR-1 World Action Model (per-step prediction)
                    _, action = policy.predict_step(
                        current_obs=current_img,
                        instruction=task,
                    )
                else:
                    raise TypeError(f"Unknown policy interface for {type(policy)}")

                # Step 2: Step environment
                obs, reward, done, info = self.env.step(action)
                if info.get("success", False):
                    ep_success = True

            successes.append(ep_success)
            episode_lengths.append(step_count)
            task_results.setdefault(task, []).append(ep_success)

        success_rate = float(np.mean(successes))
        mean_steps = float(np.mean(episode_lengths))

        # Per-task success breakdown
        task_breakdown = {t: float(np.mean(res)) for t, res in task_results.items()}

        return {
            "policy": policy_name,
            "num_episodes": num_episodes,
            "success_rate": success_rate,
            "mean_episode_length": mean_steps,
            "task_breakdown": task_breakdown,
        }
