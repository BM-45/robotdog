import os
import math
import random
import numpy as np
import pybullet as p
import pybullet_data
import gym
from gym import spaces
from stable_baselines3 import PPO, SAC
from env.puppy_env import PuppyGoalEnv

class HierarchicalNavigationEnv(gym.Env):
    metadata = {'render.modes': ['human','rgb_array']}

    def __init__(self,
                 ll_model_path: str,
                 algorithm: str = 'ppo',
                 render: bool = False,
                 cam_w: int = 128,
                 cam_h: int = 96):
        super().__init__()

        # — Connect once —
        if not p.isConnected():
            self._cid = p.connect(p.GUI if render else p.DIRECT)
            if render:
                # enable built-in preview buffers
                p.configureDebugVisualizer(p.COV_ENABLE_RGB_BUFFER_PREVIEW,        1, physicsClientId=self._cid)
                p.configureDebugVisualizer(p.COV_ENABLE_DEPTH_BUFFER_PREVIEW,      1, physicsClientId=self._cid)
                p.configureDebugVisualizer(p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW, 1, physicsClientId=self._cid)
        else:
            self._cid = 0

        # — Shared setup —
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0,0,-9.81, physicsClientId=self._cid)

        # — Low-level env (no random goal markers) —
        self.ll_env = PuppyGoalEnv(render=False, randomize_goal=False)

        # — Load pretrained low-level policy —
        if algorithm.lower()=='ppo':
            self.ll_model = PPO.load(ll_model_path)
        else:
            self.ll_model = SAC.load(ll_model_path)
        self.ll_model.policy.set_training_mode(False)

        # — Frame rates from paper —
        physics_hz = 240
        self.ll_hz   = 50
        self.hl_hz   = 10
        self.ll_skip = int(round(physics_hz/self.ll_hz))
        self.hl_skip = int(round(physics_hz/self.hl_hz))
        self.n_ll    = max(1, self.hl_skip//self.ll_skip)

        # — HL obs: 8-ray LIDAR —
        self.ray_count  = 8
        self.ray_length = 1.5
        self.observation_space = spaces.Box(0.0, self.ray_length,
                                            shape=(self.ray_count,), dtype=np.float32)

        # — HL action: sub-goal within ±0.5 m —
        self.subgoal_radius = 0.5
        self.action_space = spaces.Box(
            low = np.array([-self.subgoal_radius]*2, dtype=np.float32),
            high= np.array([ self.subgoal_radius]*2, dtype=np.float32),
            dtype=np.float32
        )

        # — Camera settings —
        self.cam_w = cam_w
        self.cam_h = cam_h

        # — Episode & goal box in [-2,2]^2 —
        self.step_count   = 0
        self.max_hl_steps = 200
        self.goal_box     = [-2, 2]
        self.box          = [-2.0, 2.0]
        self.global_goal  = np.zeros(2, dtype=np.float32)
        self.goal_markers = []

    def reset(self):
        # 1) sample new goal
        gx = random.uniform(*self.goal_box)
        gy = random.uniform(*self.goal_box)
        self.global_goal[:] = gx, gy

        # 2) reset low-level with that goal
        _ = self.ll_env.reset(goal=self.global_goal)

        # 3) domain randomization
        self._randomize_domain()

        # 4) draw goal circle
        for uid in self.goal_markers:
            p.removeUserDebugItem(uid, physicsClientId=self._cid)
        self.goal_markers.clear()
        segs, r = 20, 0.1
        pts = [[gx + r*math.cos(2*math.pi*i/segs),
                gy + r*math.sin(2*math.pi*i/segs), 0.02]
               for i in range(segs)]
        for i in range(segs):
            a, b = pts[i], pts[(i+1)%segs]
            uid = p.addUserDebugLine(a, b, [0,1,0], lineWidth=2,
                                     lifeTime=0, physicsClientId=self._cid)
            self.goal_markers.append(uid)

        # 5) spawn scaled obstacles
        if hasattr(self, 'obstacle_ids'):
            for oid in self.obstacle_ids:
                p.removeBody(oid, physicsClientId=self._cid)
        self.obstacle_ids = []
        for _ in range(5):
            x = random.uniform(*self.box)
            y = random.uniform(*self.box)
            oid = p.loadURDF(
                "cube_small.urdf",
                [x, y, 0.05*4.0],
                p.getQuaternionFromEuler([0,0,0]),
                useFixedBase=True,
                globalScaling=4.0,
                physicsClientId=self._cid
            )
            self.obstacle_ids.append(oid)

        self.step_count = 0

        # trigger initial camera capture for GUI preview
        _ = self._get_camera()

        return self._get_lidar()
    
    def _randomize_domain(self):
        """Randomize physics and sensor parameters each episode."""
        # — Randomize plane friction —
        plane_id = self.ll_env.plane
        p.changeDynamics(
            plane_id, -1,
            lateralFriction=random.uniform(0.5, 1.5),
            physicsClientId=self._cid
        )

        # — Randomize link masses & frictions —
        num_j = p.getNumJoints(self.ll_env.robot, physicsClientId=self._cid)
        for link_idx in range(-1, num_j):
            # link_idx=-1 is the base
            dyn = p.getDynamicsInfo(self.ll_env.robot, link_idx, physicsClientId=self._cid)
            base_mass = dyn[0]
            # scale mass ±20%
            new_mass = base_mass * random.uniform(0.8, 1.2)
            # random friction ±50%
            new_fric = random.uniform(0.2, 1.2)
            p.changeDynamics(
                self.ll_env.robot,
                link_idx,
                mass=new_mass,
                lateralFriction=new_fric,
                physicsClientId=self._cid
            )

        # — Randomize joint damping (viscous) —
        for j in self.ll_env.hips + self.ll_env.knees:
            damp = random.uniform(0.0, 0.1)
            p.changeDynamics(
                self.ll_env.robot,
                j,
                linearDamping=damp,
                angularDamping=damp,
                physicsClientId=self._cid
            )


    def _get_lidar(self):
        """8‐ray LIDAR with Gaussian noise."""
        pos, orn = p.getBasePositionAndOrientation(self.ll_env.robot,
                                                   physicsClientId=self._cid)
        yaw = p.getEulerFromQuaternion(orn)[2]

        origins, ends = [], []
        for i in range(self.ray_count):
            ang = yaw + 2*math.pi*i/self.ray_count
            dx, dy = math.cos(ang)*self.ray_length, math.sin(ang)*self.ray_length
            origins.append([pos[0], pos[1], pos[2] + 0.1])
            ends   .append([pos[0] + dx, pos[1] + dy, pos[2] + 0.1])

        hits = p.rayTestBatch(origins, ends, physicsClientId=self._cid)

        # build raw distances
        dists = []
        for (_, _, frac, _, _) in hits:
            if frac >= 1.0:
                dists.append(self.ray_length)
            else:
                dists.append(frac * self.ray_length)

        # add zero‐mean Gaussian noise σ=0.02 m
        d = np.array(dists, dtype=np.float32)
        noise = np.random.normal(0.0, 0.02, size=d.shape).astype(np.float32)
        d += noise

        # clip and return
        return np.clip(d, 0.0, self.ray_length)


    def _get_camera(self):
        """Return an RGB image from the robot’s own URDF camera_link."""
        # Get world pose of the URDF’s camera_link
        link_state = p.getLinkState(
            self.ll_env.robot,
            self.ll_env.camera_link_idx,
            physicsClientId=self._cid
        )
        cam_pos, cam_orn = link_state[0], link_state[1]

        # Convert to np.array so we can call .tolist()
        cam_pos = np.array(cam_pos, dtype=float)
        rot = np.array(p.getMatrixFromQuaternion(cam_orn), dtype=float).reshape(3, 3)

        # Camera looks along its local +X, with up = local +Z
        target = cam_pos + rot.dot(np.array([1.0, 0.0, 0.0], dtype=float))
        up     = rot.dot(np.array([0.0, 0.0, 1.0], dtype=float))

        view = p.computeViewMatrix(
            cam_pos.tolist(),
            target.tolist(),
            up.tolist()
        )
        proj = p.computeProjectionMatrixFOV(
            fov=60,
            aspect=self.cam_w / self.cam_h,
            nearVal=0.1,
            farVal=5.0
        )

        _, _, px, _, _ = p.getCameraImage(
            self.cam_w,
            self.cam_h,
            view,
            proj,
            renderer=p.ER_TINY_RENDERER,
            physicsClientId=self._cid
        )
        img = np.array(px, dtype=np.uint8).reshape(self.cam_h, self.cam_w, 4)
        rgb = img[:, :, :3].astype(np.int32)
        # add pixel noise ~ N(0,σ=5)
        noise = np.random.normal(0.0, 5.0, size=rgb.shape).astype(np.int32)
        rgb = np.clip(rgb + noise, 0, 255).astype(np.uint8)
        return rgb


    def step(self, action):
        dx, dy = np.clip(action, self.action_space.low, self.action_space.high)
        pos0, _ = p.getBasePositionAndOrientation(self.ll_env.robot,
                                                  physicsClientId=self._cid)
        start   = np.array(pos0[:2], dtype=np.float32)

        done = False
        info = {}

        for _ in range(self.n_ll):
            subgoal = start + np.array([dx,dy], dtype=np.float32)
            ll_obs  = self.ll_env._get_obs()
            ll_act, _ = self.ll_model.predict(ll_obs, deterministic=True)
            _, ll_r, ll_done, _ = self.ll_env.step(ll_act, goal=subgoal)
            if ll_done:
                done = True
                info['low_level_done'] = True
                break

        # HL reward
        pos1, _ = p.getBasePositionAndOrientation(self.ll_env.robot,
                                                  physicsClientId=self._cid)
        delta = np.array(pos1[:2], dtype=np.float32) - start
        vec   = np.array([dx,dy], dtype=np.float32)
        unit  = vec/np.linalg.norm(vec) if np.linalg.norm(vec)>1e-6 else np.zeros(2)
        hl_r  = float(np.dot(delta, unit))

        # success / timeout
        if np.linalg.norm(pos1[:2] - self.global_goal) < 0.05:
            done = True; hl_r += 50.0; info['success'] = True
        self.step_count += 1
        if self.step_count >= self.max_hl_steps:
            done = True; info['timeout'] = True

        # trigger camera capture every step for GUI preview
        _ = self._get_camera()

        return self._get_lidar(), hl_r, done, info

    def render(self, mode='human'):
        if mode=='rgb_array':
            return self._get_camera()
        # else: do nothing, GUI preview buffers update automatically

    def close(self):
        self.ll_env.close()
        if self._cid != 0:
            p.disconnect(self._cid)
