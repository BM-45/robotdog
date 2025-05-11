from stable_baselines3 import PPO  # or SAC, TD3, DDPG…
from stable_baselines3.common.vec_env import DummyVecEnv
from puppy_env import PuppyGoalEnv

if __name__ == "__main__":
    env = DummyVecEnv([lambda: PuppyGoalEnv(render=False)])
    model = PPO(
        "MlpPolicy", env,
        verbose=1,
        learning_rate=2.4e-5,
        n_steps=1024, 
        gamma=0.98187,
        ent_coef=0.01,
        clip_range=0.166,
        batch_size=64,
        tensorboard_log="./ppo_puppy_tb/"
    )
    model.learn(total_timesteps=1_000_000)
    model.save("ppo_puppy_goal")