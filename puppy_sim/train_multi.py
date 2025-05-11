# train_multi.py
from stable_baselines3 import PPO
from env import QuadrupedLocomotionEnv, QuadrupedNavigationEnv

# Train low-level policy (locomotion controller)
low_env = QuadrupedLocomotionEnv(render=False)
low_model = PPO("MlpPolicy", low_env, verbose=1)
low_model.learn(total_timesteps=100000)   # e.g. 1e6 timesteps
low_model.save("low_level_policy")
low_env.close()

# Train high-level policy (navigation controller) using the learned low-level policy
high_env = QuadrupedNavigationEnv(low_level_model_path="low_level_policy.zip", render=False)
high_model = PPO("CnnPolicy", high_env, verbose=1)
high_model.learn(total_timesteps=50000)   # e.g. 5e5 timesteps
high_model.save("high_level_policy")

# Evaluate the trained high-level policy
episodes = 5
success_count = 0
collision_count = 0
fall_count = 0
for ep in range(episodes):
    obs = high_env.reset()
    done = False
    while not done:
        # High-level policy selects latent command based on vision
        action, _ = high_model.predict(obs, deterministic=True)
        obs, reward, done, info = high_env.step(action)
        if done:
            if info.get("success"):
                success_count += 1
            if info.get("collision"):
                collision_count += 1
            if info.get("fallen"):
                fall_count += 1

print(f"Evaluation over {episodes} episodes: "
      f"Successes={success_count}, Collisions={collision_count}, Falls={fall_count}")

high_env.close()
