# evaluate_obstacles.py

import os
import math
import numpy as np
import pybullet as p
import pybullet_data
from stable_baselines3 import PPO
from puppy_env import PuppyGoalEnv

# ----- ENVIRONMENTS WITH OBSTACLES -----

class PuppySparseObstacleEnv(PuppyGoalEnv):
    """Adds three fixed box obstacles."""
    def _build_sim(self):
        super()._build_sim()
        self.obstacle_ids = []
        # fixed obstacle positions (x, y, z)
        positions = [
            [0.5, 0.2, 0.05],
            [0.7, 0.8, 0.05],
            [0.2, 0.7, 0.05],
        ]
        for pos in positions:
            col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.05]*3)
            vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.05]*3, rgbaColor=[1,0,0,1])
            oid = p.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=col,
                baseVisualShapeIndex=vis,
                basePosition=pos
            )
            self.obstacle_ids.append(oid)

class PuppyDenseObstacleEnv(PuppyGoalEnv):
    """Adds a 3×3 grid of box obstacles (except near start)."""
    def _build_sim(self):
        super()._build_sim()
        self.obstacle_ids = []
        # grid in [0.2,0.8] × [0.2,0.8]
        coords = np.linspace(0.2, 0.8, 3)
        for x in coords:
            for y in coords:
                # skip if too close to start (0,0)
                if math.hypot(x, y) < 0.2:
                    continue
                pos = [x, y, 0.05]
                col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.05]*3)
                vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.05]*3, rgbaColor=[1,0,0,1])
                oid = p.createMultiBody(
                    baseMass=0,
                    baseCollisionShapeIndex=col,
                    baseVisualShapeIndex=vis,
                    basePosition=pos
                )
                self.obstacle_ids.append(oid)

# ----- EVALUATION ROUTINE -----

def evaluate(env, model, n_episodes=20, max_steps=1000):
    """
    Runs n_episodes in `env` under `model`.
    Returns (avg_return, success_rate, avg_collisions).
    """
    returns = []
    successes  = 0
    collisions = 0

    for ep in range(n_episodes):
        obs = env.reset()
        total_r = 0.0
        ep_coll = 0
        for _ in range(max_steps):
            action, _ = model.predict(obs, deterministic=True)
            obs, r, done, _ = env.step(action)
            total_r += r

            # check collisions: count any contact with obstacles
            for oid in getattr(env, "obstacle_ids", []):
                if p.getContactPoints(env.robot, oid):
                    ep_coll += 1

            if done:
                # success if reward included success_bonus
                successes += 1
                break

        returns.append(total_r)
        collisions += ep_coll

    avg_ret      = np.mean(returns)
    success_rate = successes / n_episodes
    avg_col      = collisions / n_episodes
    return avg_ret, success_rate, avg_col

if __name__ == "__main__":
    # 1) Load your trained model
    model_path = os.path.join("models", "ppo_puppy_multimodal.zip")
    model = PPO.load(model_path)

    # 2) Prepare environments to test
    envs = {
        "no_obstacles": PuppyGoalEnv(render=False),
        "sparse":       PuppySparseObstacleEnv(render=False),
        "dense":        PuppyDenseObstacleEnv(render=False),
    }

    # 3) Evaluate each
    for name, env in envs.items():
        avg_r, succ, avg_c = evaluate(env, model, n_episodes=20, max_steps=1000)
        print(f"[{name}]  Return: {avg_r:.2f},  Success: {succ*100:.1f}%,  Collisions: {avg_c:.1f}")
