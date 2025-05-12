
import numpy as np
import argparse
from stable_baselines3 import PPO, SAC, TD3, DQN, DDPG  # swap to SAC, TD3, DDPG if needed
from env.puppy_env import PuppyGoalEnv

def evaluate(model_cls, model_path, episodes=20, max_steps=10000, threshold=0.2, render=True):

    # load model
    model = model_cls.load(model_path)

    env = PuppyGoalEnv(render=render)
    returns = []
    successes = 0

    for ep in range(episodes):
        obs = env.reset()
        total_reward = 0.0

        for step in range(max_steps):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, _ = env.step(action)
            total_reward += reward

            # check if goal reached 
            dist = np.linalg.norm(obs[-2:])
            if dist < threshold:
                print(f"distance: {dist:.3f}, reward: {reward:.3f}, done: {done}")
                successes += 1
                break

        returns.append(total_reward)

    mean_return = np.mean(returns)
    success_rate = successes / episodes

    print(f"  Evaluation over {episodes} episodes")
    print(f"  Mean return   : {mean_return:.2f}")
    print(f"  Success rate  : {success_rate*100:.1f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate PuppyGoalEnv policy")
    parser.add_argument("--algo",     type=str,   default="PPO",
                        help="algorithm: PPO, SAC, TD3, DDPG")
    parser.add_argument("--model",    type=str,   default="ppo_puppy_goal",
                        help="path to saved model (no .zip needed if already included)")
    parser.add_argument("--episodes", type=int,   default=2)
    parser.add_argument("--steps",    type=int,   default=2000)
    parser.add_argument("--thresh",   type=float, default=0.2,
                        help="distance threshold for success")
    parser.add_argument("--render",   action="store_true", default=True,
                        help="render PyBullet GUI during eval")
    args = parser.parse_args()

    algos = {"PPO": PPO, "SAC": SAC, "DQN": DQN, 'DDPG': DDPG}  # extend with {"SAC": SAC, "TD3": TD3, ...}
    if args.algo not in algos:
        raise ValueError(f"Unsupported algo {args.algo}; choose from {list(algos)}")

    evaluate(
        model_cls   = algos[args.algo],
        model_path  = args.model,
        episodes    = args.episodes,
        max_steps   = args.steps,
        threshold   = args.thresh,
        render      = args.render,
    )
