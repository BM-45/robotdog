import gym
from puppy_sim.pybullet_env import PuppyEnv
from stable_baselines3 import PPO

def main():
    env = PuppyEnv(render=True)
    model = PPO("MlpPolicy", env, verbose=1)
    model.learn(total_timesteps=10000)
    model.save("ppo_puppy_model")
    env.close()

if __name__ == "__main__":
    main()