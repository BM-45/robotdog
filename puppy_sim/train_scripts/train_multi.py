# train_multi.py
import argparse
from stable_baselines3 import PPO
from puppy_sim.env.env import HierarchicalNavigationEnv

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ll_model", type=str, default="ppo_puppy_goal",
                        help="path to pretrained low-level policy")
    parser.add_argument("--algo", choices=["ppo","sac"], default="ppo",
                        help="which low-level algorithm was used")
    parser.add_argument("--steps", type=int, default=300_000,
                        help="number of high-level training steps")
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()

    env = HierarchicalNavigationEnv(
        ll_model_path=args.ll_model,
        algorithm=args.algo,
        render=args.render
    )

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        batch_size=256,
        n_steps=env.hl_skip  # collect one high-level action per batch
    )
    model.learn(total_timesteps=args.steps)
    model.save("hierarchical_high_level")
    env.close()
