# Project README

## Overview
This project uses Docker to run a containerized application. Use the provided scripts to build the Docker image and start the container.

## Prerequisites
- **Docker:** Make sure Docker is installed and running on your system.
- **X Server:**  
    - **Windows:** Install [VcXsrv](https://sourceforge.net/projects/vcxsrv/).  
    - **macOS:** Install [XQuartz](https://www.xquartz.org/).

## Building the Docker Image
Run the `docker_build.sh` script to build the Docker image:
```bash
bash docker_build.sh
```

## Starting the Docker Container
Use the `start_docker_instance.py` script to start the Docker container:
```bash
python start_docker_instance.py
```

## Configuring the X Server
- **For Windows (VcXsrv):**
    1. Install VcXsrv.
    2. While configuring Select Multiple windows,Start no client, and tick all the boxes. 

- **For macOS (XQuartz):**
    1. Install XQuartz.
    2. Open XQuartz and go to Preferences > Security. Check "Allow connections from network clients."
    3. Restart XQuartz and configure the DISPLAY environment variable in your Docker container.


Based on the files and folders shown in your repository structure, here's a complete and meaningful `README.md` file you can use:

---

# 🐾 RobotDog - Reinforcement Learning Based Path Planning

This project simulates a quadruped robot (PuppyPi) navigating toward a goal using reinforcement learning techniques. It supports multiple RL algorithms and provides a complete simulation environment with Docker-based setup.

---

## 📁 Repository Structure

```
├── .vscode/                 # VSCode config (e.g., launch settings, debugging)
├── deliverables/            # Reports, results, and project documentation
├── puppy_sim/               # Core simulation environment (URDFs, environment code)
├── .gitignore               # Git exclusions
├── Dockerfile               # Docker setup for the simulation
├── README.md                # Project overview and instructions
├── docker_build.sh          # Script to build the Docker container
├── requirements.txt         # Python dependencies
├── start_docker_instance.py # Script to launch the simulation in Docker
```

---

## 🚀 Features

* ✅ Custom-built simulation environment for PuppyPi quadruped
* ✅ Support for PPO, SAC, DDPG, and TD3 algorithms
* ✅ Dockerized environment for reproducibility
* ✅ Visual debugging via PyBullet GUI
* ✅ Modular reward function and trajectory logging
* ✅ Domain randomization ready

---

## 📦 Setup Instructions

### 1. Clone the Repository

```bash
git clone https://github.com/prshanthreddy/robotdog.git
cd robotdog/puppy_sim
```

---

## 🧠 Algorithms Supported

This simulation has been tested with the following RL algorithms via Stable-Baselines3:

* PPO (Proximal Policy Optimization)
* SAC (Soft Actor Critic)
* TD3 (Twin Delayed DDPG)
* DDPG (Deep Deterministic Policy Gradient)

In the folder train_scripts.

---

## 📄 Deliverables

All final reports, results, charts, and evaluations are available under the `deliverables/` folder.

---

## 🛠️ Developer Notes

* Use `.vscode/` for pre-configured debugging
* `requirements.txt` lists all Python libraries needed if using outside Docker
* Reinforcement learning and URDF and simulation logic is inside `puppy_sim/`.

---

## 🧪 Example Use Cases

* Train the robot to reach random goals
* Evaluate performance of different algorithms

---


---


