
import numpy as np
import gym
from gym import spaces
from stable_baselines3 import DQN
from stable_baselines3.common.vec_env import DummyVecEnv
from puppy_sim.env.puppy_env import PuppyGoalEnv

class DiscreteActionWrapper(gym.ActionWrapper):
    """
    Discretizes a continuous Box action space into a MultiDiscrete grid
    so that DQN can operate.
    """
    def __init__(self, env, bins_per_dim=5):
        super().__init__(env)
        self.bins = bins_per_dim
        # now a vector of length 8, each entry in [0..bins-1]
        self.action_space = spaces.MultiDiscrete([bins_per_dim]*env.action_space.shape[0])

    def action(self, act):
        # map each discrete index to a continuous [-1,1] value
        cont = []
        for i, a in enumerate(act):
            low, high = self.env.action_space.low[i], self.env.action_space.high[i]
            # evenly spaced
            val = low + (high - low) * (a / (self.bins - 1))
            cont.append(val)
        return np.array(cont, dtype=np.float32)

if __name__ == "__main__":
    # wrap the env
    def make_env(): return DiscreteActionWrapper(PuppyGoalEnv(render=True), bins_per_dim=7)
    env = DummyVecEnv([make_env])

    model = DQN(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=1e-3,
        buffer_size=50_000,
        learning_starts=1_000,
        batch_size=64,
        gamma=0.99,
        target_update_interval=1_000,
        exploration_fraction=0.1,
        exploration_final_eps=0.02,
        tensorboard_log="./dqn_puppy_tb/"
    )
    model.learn(total_timesteps=1_00_000)
    model.save("dqn_puppy_goal")
