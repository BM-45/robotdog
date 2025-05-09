import os
import pandas as pd
import matplotlib.pyplot as plt

# path to your monitor log (skip the header row "#…")
log_csv = os.path.join("logs", "monitor.csv")
df = pd.read_csv(log_csv, comment="#")

# the Monitor format: 
#  columns: r (reward), l (episode length), t (timestamp)
# we'll plot a rolling mean of reward and success (r>threshold)
threshold = 0.2
df["success"] = (df["r"] > threshold).astype(int)

# cumulative timesteps on x-axis
df["timesteps"] = df["l"].cumsum()

# rolling windows
df["rew_smooth"] = df["r"].rolling(window=20, min_periods=1).mean()
df["succ_rate"] = df["success"].rolling(window=20, min_periods=1).mean()

plt.figure(figsize=(8,4))
plt.plot(df["timesteps"], df["rew_smooth"])
plt.title("Episode Reward (rolling mean)")
plt.xlabel("Timesteps"); plt.ylabel("Reward")
plt.grid(True)
plt.tight_layout()
plt.show()

plt.figure(figsize=(8,4))
plt.plot(df["timesteps"], df["succ_rate"])
plt.title("Success Rate (rolling 20 ep)")
plt.xlabel("Timesteps"); plt.ylabel("Success Rate")
plt.grid(True)
plt.tight_layout()
plt.show()
