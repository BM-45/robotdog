from tensorboard.backend.event_processing import event_accumulator
import matplotlib.pyplot as plt

# 1) Point to your SB3 log dir
LOG_DIR = "./ppo_puppy_tb/"

# 2) Load *all* scalar data (set 0 to load everything)
ea = event_accumulator.EventAccumulator(
    LOG_DIR,
    size_guidance={event_accumulator.SCALARS: 0},
)
ea.Reload()

# 3) Check available tags
print("Scalars in log:", ea.Tags()["scalars"])

# 4) Pull out the two you care about:
#    - rollout/ep_rew_mean   (mean episode reward, per rollout)
#    - rollout/success_rate  (if you set `info_keywords=("is_success",)` earlier)
rew_events = ea.Scalars("rollout/ep_rew_mean")
steps      = [e.step  for e in rew_events]
rewards    = [e.value for e in rew_events]

# 5) Plot Mean Episode Reward
plt.figure(figsize=(8,4))
plt.plot(steps, rewards, label="ep_rew_mean")
plt.title("Mean Episode Reward")
plt.xlabel("Timesteps")
plt.ylabel("Reward")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# 6) If you also have success_rate logged, uncomment this:
# succ_events = ea.Scalars("rollout/success_rate")
# steps_s = [e.step  for e in succ_events]
# succ   = [e.value for e in succ_events]
# plt.figure(figsize=(8,4))
# plt.plot(steps_s, succ, label="success_rate")
# plt.title("Success Rate")
# plt.xlabel("Timesteps")
# plt.ylabel("Success Rate")
# plt.grid(True)
# plt.legend()
# plt.tight_layout()
# plt.show()
