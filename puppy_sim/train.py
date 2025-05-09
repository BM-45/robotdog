from stable_baselines3 import PPO  # or SAC, TD3, DDPG…
from stable_baselines3.common.vec_env import DummyVecEnv
from puppy_env import PuppyGoalEnv

if __name__ == "__main__":
    env = DummyVecEnv([lambda: PuppyGoalEnv(render=False)])
    model = PPO(
        "MlpPolicy", env,
        verbose=1,
        learning_rate=3e-3,
        batch_size=2048,
        n_epochs=10,
        tensorboard_log="./ppo_puppy_tb/"
    )
    model.learn(total_timesteps=3_00_000)
    model.save("ppo_puppy_goal")
