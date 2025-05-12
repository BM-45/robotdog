
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv
from puppy_sim.env.puppy_env import PuppyGoalEnv

if __name__ == "__main__":
    # make vectorized env (render=True if you want to watch)
    env = DummyVecEnv([lambda: PuppyGoalEnv(render=True)])
    model = SAC(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=3e-4,
        batch_size=256,
        tau=0.005,
        gamma=0.9,
        buffer_size=100_000,
        train_freq=1,
        gradient_steps=1,
        learning_starts=1000,
        ent_coef="auto",
        target_update_interval=1_000,
        tensorboard_log="./sac_puppy_tb/"
    )
    model.learn(total_timesteps=25_000)
    model.save("sac_puppy_goal")
