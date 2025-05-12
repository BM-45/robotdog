# evaluate_hierarchical.py

import argparse
import numpy as np
from stable_baselines3 import PPO, SAC
from env.env import HierarchicalNavigationEnv

def evaluate(ll_model_path, hl_model_path, algo, episodes=10, render=False):
    # 1) Build the hierarchical env with the **low-level** model
    env = HierarchicalNavigationEnv(
        ll_model_path=ll_model_path,
        algorithm=algo,
        render=render
    )

    # 2) Load the **high-level** policy
    if algo.lower() == "ppo":
        hl_model = PPO.load(hl_model_path)
    else:
        hl_model = SAC.load(hl_model_path)

    stats = {"success": 0, "timeout": 0, "low_level_done": 0}

    for ep in range(1, episodes+1):
        obs = env.reset()
        done = False
        ep_info = {"success": False, "timeout": False, "low_level_done": False}
        count = 0

        while not done or count < 1000:
            # high-level picks sub-goal from lidar obs
            action, _ = hl_model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)

            # record any flags
            for key in ep_info:
                if info.get(key, False):
                    ep_info[key] = True
            count += 1

        # tally episode result
        for k, v in ep_info.items():
            if v:
                stats[k] += 1

        print(f"Episode {ep}: {ep_info}")

    env.close()

    # summary
    print("\n=== Evaluation Summary ===")
    for k, cnt in stats.items():
        print(f"{k:<15}: {cnt}/{episodes} ({cnt/episodes*100:.1f}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ll_model",  type=str,  default="models/ppo_puppy_goal",
                        help="path to LOW-level policy (.zip)")
    parser.add_argument("--hl_model",  type=str,  default="models/hierarchical_high_level",
                        help="path to HIGH-level policy (.zip)")
    parser.add_argument("--algo",      choices=["ppo","sac"], default="ppo",
                        help="which algorithm used for low-level")
    parser.add_argument("--episodes",  type=int, default=1,
                        help="number of eval episodes")
    parser.add_argument("--render",    action="store_true",
                        help="turn on GUI")
    args = parser.parse_args()

    evaluate(args.ll_model, args.hl_model, args.algo,
             episodes=args.episodes, render=args.render)
