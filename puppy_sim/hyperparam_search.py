import os
import optuna
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import EvalCallback
from puppy_sim.env.puppy_env import PuppyGoalEnv

def optimize_ppo(trial):
    # suggest hyperparams
    lr      = trial.suggest_loguniform("learning_rate", 1e-5, 1e-3)
    n_steps = trial.suggest_categorical("n_steps", [128, 256, 512, 1024])
    gamma   = trial.suggest_uniform("gamma", 0.9, 0.9999)
    ent_coef= trial.suggest_loguniform("ent_coef", 1e-8, 1e-1)
    clip    = trial.suggest_uniform("clip_range", 0.1, 0.4)
    batch   = trial.suggest_categorical("batch_size", [64, 128, 256])

    # env & eval callback
    def make_env(): return PuppyGoalEnv(render=False)
    env = DummyVecEnv([make_env])
    eval_env = DummyVecEnv([make_env])
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path="optuna_best/",
        log_path="optuna_logs/",
        eval_freq=10_000,
        deterministic=True,
        render=False
    )

    model = PPO(
        "MlpPolicy", env,
        learning_rate=lr,
        n_steps=n_steps,
        batch_size=batch,
        gamma=gamma,
        ent_coef=ent_coef,
        clip_range=clip,
        n_epochs=10,
        verbose=0,
    )
    model.learn(total_timesteps=100_000, callback=eval_cb)
    # best_mean_reward is logged by EvalCallback
    return eval_cb.best_mean_reward

if __name__ == "__main__":
    study = optuna.create_study(direction="maximize")
    study.optimize(optimize_ppo, n_trials=20)
    print("Best hyperparameters:", study.best_params)
