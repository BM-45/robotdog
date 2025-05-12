import os
import math
import numpy as np
import pybullet as p
import pybullet_data
import gym
from gym import spaces



class PuppyGoalEnv(gym.Env):
    """
    Gym environment for a quadruped PuppyPi robot in PyBullet
    that learns to move to a random goal within a 1×1 box.
    """

    def __init__(self, render=False , randomize_goal=True):
        super().__init__()
        self.randomize_goal = randomize_goal

        # — Environment parameters — 
        self.survival = 0.00001
        self.success_thresh = 0.1     # distance to goal for success
        self.max_steps      = 2500    # episode timeout
        self.time_penalty   = 0.01   # per‐step cost
        self.success_bonus  = +100.0   # reward on reaching goal
 
        # — Reward weights —
        self.w_vel   = 0.1     # reward for velocity toward goal
        self.w_dist  = 0.1     # penalty proportional to distance
        self.w_act   = 0.0001   # penalty on magnitude of actions
        self.w_yaw   = 0.001     # penalty for yaw misalignment

        # — PyBullet setup —
        self._render = render
        if not p.isConnected():
            if self._render:
                self._cid = p.connect(p.GUI)
            else:
                self._cid = p.connect(p.DIRECT)
        else:
            # Reuse the already-opened connection (id 0)
            self._cid = 0

        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        self.dt = 1.0 / 240.0
        p.setTimeStep(self.dt)
        p.setPhysicsEngineParameter(numSolverIterations=50)

        # — Action & Observation spaces —
        # 8‐dim action: normalized hip/knee targets in [-1,1]
        self.action_space = spaces.Box(-1.0, 1.0, (8,), dtype=np.float32)
        # 26‐dim observation: 
        # [hip_pos(4), knee_pos(4), hip_vel(4), knee_vel(4),
        #  base_xy(2), base_vel_xy(2), orientation_quat(4),
        #  goal_dx(1), goal_dy(1)]
        obs_low  = -np.inf * np.ones(26, dtype=np.float32)
        obs_high =  np.inf * np.ones(26, dtype=np.float32)
        self.observation_space = spaces.Box(obs_low, obs_high, dtype=np.float32)

        # — Goal sampling box [0,1]×[0,1] —
        self.goal_box = [0, 0.5]

        # placeholders
        self.step_count   = 0
        self.goal         = np.zeros(2, dtype=np.float32)
        self.goal_markers = []
        self.prev_dist    = 0

        self.trajectory = []

        # build initial simulation
        self._build_sim()


    def _build_sim(self):
        """(Re)load plane and robot into the current simulation."""
        p.resetSimulation()
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(self.dt)

        # plane
        self.plane = p.loadURDF("plane.urdf")
        p.changeDynamics(self.plane, -1, lateralFriction=1.0)

        # robot
        urdf_path = os.path.join("src", "puppy_description", "urdf", "puppy.urdf")
        self.robot = p.loadURDF(
            urdf_path,
            [0, 0, 0.3],
            p.getQuaternionFromEuler([0, 0, 0]),
            useFixedBase=False
        )
        # add friction to feet
        for j in range(p.getNumJoints(self.robot)):
            p.changeDynamics(self.robot, j, lateralFriction=1.0)

        # identify hip & knee joints
        info  = [p.getJointInfo(self.robot, i) for i in range(p.getNumJoints(self.robot))]
        names = [i[1].decode() for i in info]
        legs  = ("lf", "rf", "lb", "rb")
        self.hips  = [names.index(f"{leg}_joint1") for leg in legs]
        self.knees = [names.index(f"{leg}_joint2") for leg in legs]

        # disable default motors
        for j in self.hips + self.knees:
            p.setJointMotorControl2(self.robot, j, p.POSITION_CONTROL, force=0)

        # --- NEW: find camera_link index ---
        self.camera_link_idx = None
        num_j = p.getNumJoints(self.robot, physicsClientId=self._cid)
        for j in range(num_j):
            joint_info = p.getJointInfo(self.robot, j, physicsClientId=self._cid)
            link_name = joint_info[12].decode('utf-8')
            if link_name == "camera_link":
                self.camera_link_idx = j
                break
        if self.camera_link_idx is None:
            raise ValueError("camera_link not found in puppy.urdf")

    def reset(self, goal=None):
        """Reset simulation, robot pose, and sample a new goal."""
        # print(f"ENV RESET CALLED. Previous episode step_count: {self.step_count}")
        self.step_count = 0
        # rebuild sim (plane, robot, joints)
        self._build_sim()

        pos, _ = p.getBasePositionAndOrientation(self.robot)
        self.trajectory = [np.array(pos[:2], dtype=np.float32)]

        # reset joint states to zero
        for j in self.hips + self.knees:
            p.resetJointState(self.robot, j, targetValue=0.0, targetVelocity=0.0)

        # decide goal
        gx = gy = 0.0
        if goal is None and self.randomize_goal:
            gx = np.random.uniform(*self.goal_box)
            gy = np.random.uniform(*self.goal_box)
            self.goal[:] = gx, gy
        elif goal is not None:
            self.goal[:] = goal
            gx, gy = self.goal

        # clear old markers
        for mid in self.goal_markers:
            p.removeUserDebugItem(mid)
        self.goal_markers.clear()
        self.prev_dist = 0

        # draw goal circle (radius=0.1 m)
        segs, r = 20, 0.1
        pts = []
        for i in range(segs):
            theta = 2 * math.pi * i / segs
            x = gx + r * math.cos(theta)
            y = gy + r * math.sin(theta)
            pts.append([x, y, 0.02])
        for i in range(segs):
            a, b = pts[i], pts[(i+1) % segs]
            lid = p.addUserDebugLine(a, b, [1, 0, 0], lineWidth=1, lifeTime=0)
            self.goal_markers.append(lid)
        
        return self._get_obs()

    def step(self, action, goal=None):
        """Apply action, step simulation, compute reward, and check termination."""
        # if the caller passed in a new goal, override it here
        if goal is not None:
            self.goal = np.array(goal, dtype=np.float32)
        self.step_count += 1

        pos, _ = p.getBasePositionAndOrientation(self.robot)
        self.trajectory = [np.array(pos[:2], dtype=np.float32)]

        # map action → joint targets
        hip_tg  = action[:4] * 0.5           
        knee_tg = 0.4 + action[4:] * 0.4 
        for i, j in enumerate(self.hips):
            p.setJointMotorControl2(self.robot, j,
                                    controlMode=p.POSITION_CONTROL,
                                    targetPosition=hip_tg[i],
                                    force=5.0)
        for i, j in enumerate(self.knees):
            p.setJointMotorControl2(self.robot, j,
                                    controlMode=p.POSITION_CONTROL,
                                    targetPosition=knee_tg[i],
                                    force=5.0)

        # step physics
        p.stepSimulation()

        obs    = self._get_obs()
        reward = self._compute_reward(action, obs)
        

        # check success
        dx, dy= obs[-2], obs[-1]
        dist = math.hypot(dx, dy)
        done = False
        success = dist < self.success_thresh
        if success:
            reward += self.success_bonus
            done = True
        elif self.step_count >= self.max_steps:
            done = True

        info = {"is_success": float(success)}
        if done:
            # cumulative path length
            path_length = float(sum(
                np.linalg.norm(self.trajectory[i+1] - self.trajectory[i])
                for i in range(len(self.trajectory)-1)
            ))
            # straight‐line (optimal) distance
            straight = float(math.hypot(*(self.goal - self.trajectory[0])))
            # efficiency = straight_line / actual_path_length (≤1)
            efficiency = straight / path_length if path_length>0 else 0.0

            info.update({
                "path_length": path_length,
                "path_efficiency": efficiency
            })
        # print(f"Env Step: {self.step_count}, Dist: {dist:.3f}, Reward: {reward:.3f}, Done: {done}, Goal: {self.goal}, Position: {obs[16:18]}")

        return obs, reward, done, info
        # self.prev_dist = math.hypot(dx, dy)

        
        # print(f"Action: {action}, Hip Targets: {hip_tg}, Knee Targets: {knee_tg}")
        # if done:
        #     print(f"EPISODE TERMINATED: Reason - {'Goal Reached' if dist < self.success_thresh else 'Max Steps Reached'}")
        # return obs, reward, done, {}

    def _get_obs(self):
        """Read out joint states, base state, and goal vector."""
        hip_pos, hip_vel = [], []
        knee_pos, knee_vel = [], []
        for h, k in zip(self.hips, self.knees):
            hp, hv, _, _ = p.getJointState(self.robot, h)
            kp, kv, _, _ = p.getJointState(self.robot, k)
            hip_pos.append(hp);   hip_vel.append(hv)
            knee_pos.append(kp); knee_vel.append(kv)

        pos, orn  = p.getBasePositionAndOrientation(self.robot)
        vel, _    = p.getBaseVelocity(self.robot)
        dx, dy    = self.goal - np.array(pos[:2], dtype=np.float32)

        obs = np.concatenate([
            hip_pos, knee_pos,
            hip_vel, knee_vel,
            pos[:2], vel[:2],
            orn, [dx, dy]
        ]).astype(np.float32)
        return obs

    def _compute_reward(self, action, obs):
        # Extract necessary state variables from observation
        dx, dy = obs[24], obs[25]                   # goal vector (goal_x - base_x, goal_y - base_y)
        dist = math.hypot(dx, dy)                   # distance to goal
        vel_x, vel_y = obs[18], obs[19]             # base linear velocity in x and y
        # Unit vector toward the goal
        if dist > 1e-2:
            ux, uy = dx / dist, dy / dist
        else:
            ux, uy = 0.0, 0.0
        # Velocity component toward goal (dot product of velocity and goal unit vector)
        vel_toward_goal = vel_x * ux + vel_y * uy
        # Yaw misalignment (absolute difference between base yaw and goal direction yaw)
        orn = obs[20:24]                            # base orientation quaternion (x, y, z, w)
        yaw = p.getEulerFromQuaternion(orn)[2]      # current base yaw angle (in radians)
        target_yaw = math.atan2(dy, dx)             # yaw angle pointing from robot to goal
        yaw_error = target_yaw - yaw
        # Normalize yaw error to [-pi, pi]
        yaw_error = (yaw_error + math.pi) % (2 * math.pi) - math.pi
        yaw_error = abs(yaw_error)/math.pi         # yaw error in [0,1] (normalized)
        # Compute reward components with respective weights
        reward = self.survival                      # constant survival bonus each timestep
        # reward += -self.w_dist * dist               # negative distance to goal penalty
        reward += self.w_vel * vel_toward_goal      # velocity toward goal (directional reward)
        reward += -self.w_yaw * yaw_error           # yaw misalignment penalty
        reward += -self.w_act * float(np.sum(np.abs(action)))/8  # action magnitude penalty
        return float(reward)

