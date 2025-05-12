
from stable_baselines3 import DDPG
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.noise import NormalActionNoise
import numpy as np
from puppy_sim.env.puppy_env import PuppyGoalEnv

if __name__ == "__main__":
    env = DummyVecEnv([lambda: PuppyGoalEnv(render=False)])
    n_actions = env.action_space.shape[-1]
    action_noise = NormalActionNoise(mean=np.zeros(n_actions), sigma=0.1*np.ones(n_actions))

    model = DDPG(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=1e-3,
        buffer_size=100_000,
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        train_freq=(1, "episode"),
        gradient_steps=1,
        action_noise=action_noise,
        tensorboard_log="./ddpg_puppy_tb/"
    )
    model.learn(total_timesteps=1_00_000)
    model.save("ddpg_puppy_goal")
