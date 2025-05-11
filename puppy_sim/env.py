# env.py
import os
import math
import numpy as np
import pybullet as p
import pybullet_data
import gym

class QuadrupedBaseEnv(gym.Env):
    """Base PyBullet env for a quadruped with common setup and utilities."""
    metadata = {'render.modes': ['human', 'rgb_array']}

    def __init__(self, render=False):
        # Connect to PyBullet simulation
        if render:
            self.physics_client = p.connect(p.GUI)
        else:
            self.physics_client = p.connect(p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        self.time_step = 1.0 / 50.0
        p.setTimeStep(self.time_step)
        # Load plane and robot
        self.plane_id = p.loadURDF("plane.urdf")
        start_pos = [0, 0, 0.28]
        start_ori = p.getQuaternionFromEuler([0, 0, 0])
        urdf_path = os.path.join("src", "puppy_description", "urdf", "puppy.urdf")
        self.robot_id = p.loadURDF(urdf_path, start_pos, start_ori)
        # Disable default motors and configure joints
        self.num_joints = p.getNumJoints(self.robot_id)
        for j in range(self.num_joints):
            p.setJointMotorControl2(self.robot_id, j, p.VELOCITY_CONTROL, force=0)
        # Map each leg's foot to its two joint indices (assuming 4 legs, 2 joints each)
        self.leg_link_ids = [[0, 1], [2, 3], [4, 5], [6, 7]]
        # Initial joint positions and range (assuming legs start folded upward at 90 degrees)
        self.initial_joint_positions = [math.pi/2] * self.num_joints
        self.joint_range = math.pi/2
        # For IMU acceleration calculation
        self._last_lin_vel = np.zeros(3, dtype=np.float32)
        # Spaces (to be defined by subclasses)
        self.observation_space = None
        self.action_space = None

    def _reset_robot(self):
        """Reset robot base position/orientation and joint angles."""
        p.resetBasePositionAndOrientation(self.robot_id, [0, 0, 0.28], p.getQuaternionFromEuler([0, 0, 0]))
        p.resetBaseVelocity(self.robot_id, [0, 0, 0], [0, 0, 0])
        for j in range(self.num_joints):
            p.resetJointState(self.robot_id, j, self.initial_joint_positions[j], 0.0)
        self._last_lin_vel[:] = 0.0

    def _get_proprioception(self):
        """
        Get proprioceptive observation: joint angles, roll, pitch, angular velocity, linear acceleration, foot contacts.
        """
        # Joint angles
        joint_states = p.getJointStates(self.robot_id, list(range(self.num_joints)))
        angles = np.array([state[0] for state in joint_states], dtype=np.float32)
        # Base orientation (roll, pitch) from quaternion
        _, quat = p.getBasePositionAndOrientation(self.robot_id)
        roll, pitch, _ = p.getEulerFromQuaternion(quat)
        # Base velocities
        lin_vel, ang_vel = p.getBaseVelocity(self.robot_id)
        lin_vel = np.array(lin_vel, dtype=np.float32)
        ang_vel = np.array(ang_vel, dtype=np.float32)
        # Linear acceleration (finite difference of linear velocity)
        lin_acc = (lin_vel - self._last_lin_vel) / self.time_step
        self._last_lin_vel = lin_vel.copy()
        # Foot contact sensors (which feet are touching the ground)
        contacts = p.getContactPoints(self.robot_id, self.plane_id)
        foot_contacts = np.zeros(len(self.leg_link_ids), dtype=np.float32)
        for c in contacts:
            link = None
            # contact format: c[0]=bodyA, c[3]=linkIndexA, c[1]=bodyB, c[4]=linkIndexB
            if c[0] == self.robot_id and c[3] != -1:
                link = c[3]
            elif c[1] == self.robot_id and c[4] != -1:
                link = c[4]
            if link is not None:
                for i, pair in enumerate(self.leg_link_ids):
                    if link in pair:
                        foot_contacts[i] = 1.0
        # Combine all proprioceptive data
        return np.concatenate([angles, [roll, pitch], ang_vel, lin_acc, foot_contacts])

    def _check_fallen(self):
        """Check if robot has fallen (too low or tipped over)."""
        pos, quat = p.getBasePositionAndOrientation(self.robot_id)
        roll, pitch, _ = p.getEulerFromQuaternion(quat)
        return pos[2] < 0.1 or abs(roll) > 1.0 or abs(pitch) > 1.0

    def _action_to_targets(self, action):
        """Map normalized [-1,1] action vector to joint angle targets."""
        action = np.clip(action, -1.0, 1.0)
        targets = []
        for j in range(self.num_joints):
            target_angle = self.initial_joint_positions[j] + action[j] * self.joint_range
            targets.append(target_angle)
        return targets

    def close(self):
        """Disconnect the PyBullet simulation for this environment."""
        p.disconnect(self.physics_client)


class QuadrupedLocomotionEnv(QuadrupedBaseEnv):
    """Low-level locomotion environment: obs = proprioception + latent command, action = joint targets."""
    def __init__(self, render=False):
        super().__init__(render)
        # Latent command: [forward_speed (m/s), yaw_rate (rad/s)]
        self.current_cmd = np.zeros(2, dtype=np.float32)
        # Define observation and action spaces
        prop_dim = self._get_proprioception().shape[0]
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(prop_dim+2,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(self.num_joints,), dtype=np.float32)
        # Episode limits
        self.max_steps = 1000
        self.step_count = 0

    def reset(self):
        """Reset robot and sample a new random locomotion command."""
        self._reset_robot()
        # Sample a random forward speed command between -0.2 and 0.5 m/s, and yaw rate between -1 and 1 rad/s.
        self.current_cmd = np.array([
            np.random.uniform(-0.2, 0.5),
            np.random.uniform(-1.0, 1.0)
        ], dtype=np.float32)
        self.step_count = 0
        # Initial observation includes proprioception and the commanded velocity.
        return np.concatenate([self._get_proprioception(), self.current_cmd])

    def step(self, action):
        """Apply joint target action, step simulation, and compute low-level reward."""
        # Execute action: set joint targets and step physics
        targets = self._action_to_targets(np.array(action, dtype=np.float32))
        for j, target in enumerate(targets):
            p.setJointMotorControl2(self.robot_id, j, p.POSITION_CONTROL, targetPosition=target)
        p.stepSimulation()
        self.step_count += 1
        # Get new observation
        obs = np.concatenate([self._get_proprioception(), self.current_cmd])
        # Compute reward for following the commanded velocity
        lin_vel, _ = p.getBaseVelocity(self.robot_id)
        lin_vel = np.array(lin_vel, dtype=np.float32)
        _, quat = p.getBasePositionAndOrientation(self.robot_id)
        _, _, yaw = p.getEulerFromQuaternion(quat)
        # Forward speed in robot's heading direction
        forward_speed = math.cos(yaw) * lin_vel[0] + math.sin(yaw) * lin_vel[1]
        # Yaw angular velocity (rate of turn around z-axis)
        _, ang_vel = p.getBaseVelocity(self.robot_id)
        ang_vel = np.array(ang_vel, dtype=np.float32)
        yaw_rate = ang_vel[2]
        # Get commanded speeds
        v_cmd, y_cmd = self.current_cmd
        # Reward component for forward speed: encourage matching v_cmd
        if v_cmd > 0:
            fwd_reward = min(forward_speed, v_cmd)
        elif v_cmd < 0:
            fwd_reward = max(forward_speed, v_cmd)
        else:
            fwd_reward = -abs(forward_speed)  # if command is 0, penalize any movement
        # Reward component for yaw rate: encourage matching y_cmd
        if y_cmd > 0:
            yaw_reward = min(yaw_rate, y_cmd)
        elif y_cmd < 0:
            yaw_reward = max(yaw_rate, y_cmd)
        else:
            yaw_reward = -abs(yaw_rate)
        # Combine rewards (give forward motion higher weight than turning)
        reward = fwd_reward + 0.5 * yaw_reward
        # Termination conditions
        done = False
        if self._check_fallen():
            reward = -50.0
            done = True
        if self.step_count >= self.max_steps:
            done = True
        return obs, float(reward), done, {}


class QuadrupedNavigationEnv(QuadrupedBaseEnv):
    """High-level navigation environment: obs = front camera image, action = latent command (forward_speed, yaw_rate)."""
    def __init__(self, low_level_model_path, render=False, cam_w=64, cam_h=64):
        super().__init__(render)
        from stable_baselines3 import PPO
        # Load pre-trained low-level policy (frozen during high-level training)
        self.ll_model = PPO.load(low_level_model_path)
        self.ll_model.policy.set_training_mode(False)  # set policy to eval (no dropout, etc.)
        # Camera parameters
        self.cam_w = cam_w
        self.cam_h = cam_h
        # Observation space: RGB image from the robot's forward camera
        self.observation_space = gym.spaces.Box(low=0, high=255, shape=(cam_h, cam_w, 3), dtype=np.uint8)
        # Action space: latent command [forward_speed, yaw_rate]
        self.action_space = gym.spaces.Box(low=np.array([-0.3, -1.0], dtype=np.float32),
                                           high=np.array([0.5,  1.0], dtype=np.float32),
                                           dtype=np.float32)
        # Create obstacles (5 small cubes) in the environment
        self.obstacle_ids = [p.loadURDF("cube_small.urdf", [0, 0, -1], useFixedBase=True) for _ in range(5)]
        # Episode parameters
        self._max_steps = 200   # maximum high-level steps per episode
        self.step_count = 0
        self.goal = np.array([5.0, 0.0], dtype=np.float32)  # goal position (5m ahead on x-axis)

    def _reset_obstacles(self):
        """Randomize obstacle positions at the start of an episode."""
        for oid in self.obstacle_ids:
            x = np.random.uniform(2.0, 4.0)
            y = np.random.uniform(-1.0, 1.0)
            p.resetBasePositionAndOrientation(oid, [x, y, 0.05], p.getQuaternionFromEuler([0, 0, 0]))
            p.resetBaseVelocity(oid, [0, 0, 0], [0, 0, 0])

    def _get_camera_obs(self):
        """Capture an RGB image from the robot's forward-facing camera."""
        # Camera position and orientation based on robot base
        base_pos, base_quat = p.getBasePositionAndOrientation(self.robot_id)
        base_rot = np.array(p.getMatrixFromQuaternion(base_quat)).reshape(3, 3)
        # Position the camera slightly above and in front of the robot
        cam_pos = np.array(base_pos) + base_rot.dot(np.array([0.2, 0.0, 0.1]))
        # Camera look-at target (forward and slightly downward)
        cam_target = cam_pos + base_rot.dot(np.array([1.0, 0.0, -0.2]))
        up_vector = base_rot.dot(np.array([0.0, 0.0, 1.0]))
        # Compute view and projection matrices
        view_matrix = p.computeViewMatrix(cam_pos.tolist(), cam_target.tolist(), up_vector.tolist())
        proj_matrix = p.computeProjectionMatrixFOV(fov=60, aspect=self.cam_w/self.cam_h, nearVal=0.1, farVal=5.0)
        # Get camera image
        _, _, img, _, _ = p.getCameraImage(self.cam_w, self.cam_h, view_matrix, proj_matrix, renderer=p.ER_TINY_RENDERER)
        # Convert image (tuple of width*height*4 RGBA bytes) to HxWxC uint8 array
        img = np.array(img, dtype=np.uint8).reshape(self.cam_h, self.cam_w, 4)
        return img[:, :, :3]  # RGB channels

    def reset(self):
        """Reset robot and obstacles, return initial camera image."""
        self._reset_robot()
        self._reset_obstacles()
        self.step_count = 0
        return self._get_camera_obs()

    def step(self, action):
        """Apply high-level action (latent command) and step simulation via low-level controller."""
        # Ensure action is within bounds
        action = np.clip(action, self.action_space.low, self.action_space.high)
        start_x = p.getBasePositionAndOrientation(self.robot_id)[0][0]
        # Execute low-level policy for several sub-steps with the given high-level action
        for _ in range(10):  # e.g., 10 low-level control steps per one high-level step
            prop = self._get_proprioception()
            ll_obs = np.concatenate([prop, action])
            # Low-level policy decides joint actions
            ll_act, _ = self.ll_model.predict(ll_obs, deterministic=True)
            targets = self._action_to_targets(ll_act)
            for j, target in enumerate(targets):
                p.setJointMotorControl2(self.robot_id, j, p.POSITION_CONTROL, targetPosition=target)
            p.stepSimulation()
        # One high-level step completed
        self.step_count += 1
        # Observation: new camera image
        obs = self._get_camera_obs()
        # Reward: forward progress in the x-direction
        end_x = p.getBasePositionAndOrientation(self.robot_id)[0][0]
        reward = end_x - start_x
        done = False
        info = {}
        # Check for collision with any obstacle
        for oid in self.obstacle_ids:
            if p.getContactPoints(self.robot_id, oid):
                reward = -50.0
                done = True
                info['collision'] = True
                break
        # Check if robot has fallen
        if not done and self._check_fallen():
            reward = -50.0
            done = True
            info['fallen'] = True
        # Check if goal reached
        base_pos, _ = p.getBasePositionAndOrientation(self.robot_id)
        dist_to_goal = np.linalg.norm(self.goal - np.array(base_pos[:2]))
        if dist_to_goal < 0.5:
            reward += 50.0
            done = True
            info['success'] = True
        # Check if episode timed out
        if self.step_count >= self._max_steps:
            done = True
        return obs, float(reward), done, info

    def close(self):
        """Clean up: remove obstacles and disconnect from simulation."""
        for oid in self.obstacle_ids:
            p.removeBody(oid)
        super().close()
