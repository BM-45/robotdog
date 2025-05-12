import pybullet as p
import pybullet_data
import math, time, random

# Connect to PyBullet in GUI mode and configure camera previews
p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())        # for plane.urdf and other assets
p.configureDebugVisualizer(p.COV_ENABLE_RGB_BUFFER_PREVIEW, 1)
p.configureDebugVisualizer(p.COV_ENABLE_DEPTH_BUFFER_PREVIEW, 1)
p.configureDebugVisualizer(p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW, 1)

# Set up simulation timing and gravity
dt = 1.0 / 240.0
p.setTimeStep(dt)
p.setGravity(0, 0, -9.81)

# Load ground plane and increase its friction
plane_id = p.loadURDF("plane.urdf")
p.changeDynamics(plane_id, -1, lateralFriction=1.0)

# Load the PuppyPi robot URDF
robot_id = p.loadURDF("src/puppy_description/urdf/puppy.urdf", 
                      [0, 0, 0.28], p.getQuaternionFromEuler([0, 0, 0]), useFixedBase=False)
# Disable default motor control on all joints so we can use position control
num_joints = p.getNumJoints(robot_id)
for j in range(num_joints):
    p.setJointMotorControl2(robot_id, j, p.VELOCITY_CONTROL, force=0)
# Increase friction on the robot's feet (all joints links)
for j in range(num_joints):
    p.changeDynamics(robot_id, j, lateralFriction=1.0)

# Identify hip and knee joint indices for each leg by name
joint_info = [p.getJointInfo(robot_id, j) for j in range(num_joints)]
joint_names = [info[1].decode('utf-8') for info in joint_info]
legs = ("lf", "rf", "lb", "rb")  # leg identifiers: left-front, right-front, left-back, right-back
hip_indices = [joint_names.index(f"{leg}_joint1") for leg in legs]
knee_indices = [joint_names.index(f"{leg}_joint2") for leg in legs]

# Set initial joint positions to a neutral standing pose
neutral_hip = 0.0   # hips centered (legs under the body)
neutral_knee = 0.4  # knees slightly bent
for hip_idx, knee_idx in zip(hip_indices, knee_indices):
    p.resetJointState(robot_id, hip_idx, neutral_hip, 0.0)
    p.resetJointState(robot_id, knee_idx, neutral_knee, 0.0)
    # Hold initial pose using position control
    p.setJointMotorControl2(robot_id, hip_idx, p.POSITION_CONTROL, targetPosition=neutral_hip, force=50)
    p.setJointMotorControl2(robot_id, knee_idx, p.POSITION_CONTROL, targetPosition=neutral_knee, force=50)

# Let the robot settle for a moment
for _ in range(50):
    p.stepSimulation()

# Create 8 random obstacles (small green boxes) in the area [-2,2]x[-2,2]
obstacle_ids = []
for _ in range(8):
    ox = random.uniform(-1, 1)
    oy = random.uniform(-1, 1)
    # Create a small box (0.2m sides) at (ox, oy)
    col_shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.1, 0.1, 0.1])
    vis_shape = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.1, 0.1, 0.1], rgbaColor=[1, 1, 1, 1])
    obst_id = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col_shape, 
                                baseVisualShapeIndex=vis_shape, basePosition=[ox, oy, 0.1])
    obstacle_ids.append(obst_id)

# Sample a random goal position in [-2, 2] x [-2, 2] and mark it
angle = random.uniform(-math.pi, math.pi)
radius = random.uniform(0.4, 0.6)  # goal ~1 meter away
goal_x = radius * math.cos(angle)
goal_y = radius * math.sin(angle)
# Draw a red circle marker at the goal location for visualization
goal_radius = 0.1
goal_indicator_ids = []
num_segments = 20
for i in range(num_segments):
    theta1 = 2 * math.pi * i / num_segments
    theta2 = 2 * math.pi * ((i+1) % num_segments) / num_segments
    pt1 = [goal_x + goal_radius * math.cos(theta1), goal_y + goal_radius * math.sin(theta1), 0.02]
    pt2 = [goal_x + goal_radius * math.cos(theta2), goal_y + goal_radius * math.sin(theta2), 0.02]
    line_id = p.addUserDebugLine(pt1, pt2, [1, 0, 0], lineWidth=2, lifeTime=0)
    goal_indicator_ids.append(line_id)

# Gait parameters for trot
step_length = 0.4       # total swing range for hips (radians)
knee_lift   = 0.4       # extra knee bend (radians) at mid-swing
gait_freq   = 1.0       # trot frequency in cycles per second (1 Hz)
phase       = 0.0       # phase in [0,1) of the trot cycle

# Leg group definitions for trot gait
groupA = [0, 3]  # indices in hip/knee lists for left-front (0) and right-back (3) legs
groupB = [1, 2]  # indices for right-front (1) and left-back (2) legs

# Simulation loop: robot walks until it reaches the goal or max steps
max_steps = 10000
for step in range(max_steps):
    # Get current base position and orientation (yaw angle)
    base_pos, base_orn = p.getBasePositionAndOrientation(robot_id)
    base_yaw = p.getEulerFromQuaternion(base_orn)[2]
    # Check distance to goal
    dx = goal_x - base_pos[0]
    dy = goal_y - base_pos[1]
    dist_to_goal = math.hypot(dx, dy)
    if dist_to_goal < 0.1:
        print("Goal reached!")
        break

    # Determine desired yaw toward the goal
    desired_yaw = math.atan2(dy, dx)
    # Compute obstacle avoidance yaw offset
    avoid_yaw = 0.0
    for obst_id in obstacle_ids:
        # Vector from robot to obstacle
        obst_pos = p.getBasePositionAndOrientation(obst_id)[0]
        rel_x = obst_pos[0] - base_pos[0]
        rel_y = obst_pos[1] - base_pos[1]
        dist = math.hypot(rel_x, rel_y)
        if dist < 0.5:  # consider obstacles within 0.5 m
            # Angle of obstacle relative to robot's forward direction
            obs_angle = math.atan2(rel_y, rel_x) - base_yaw
            obs_angle = (obs_angle + math.pi) % (2*math.pi) - math.pi  # normalize to [-pi, pi]
            if abs(obs_angle) < math.radians(30):
                # Obstacle is in front sector -> determine turn direction
                if obs_angle >= 0:
                    # Obstacle is to the left: steer right (negative offset)
                    avoid_yaw -= math.radians(22.5)
                else:
                    # Obstacle to the right: steer left (positive offset)
                    avoid_yaw += math.radians(22.5)
    # Combine goal direction and avoidance adjustment
    target_yaw = desired_yaw + avoid_yaw
    # Calculate small turning bias based on yaw difference
    yaw_error = (target_yaw - base_yaw + math.pi) % (2*math.pi) - math.pi  # normalize diff
    turn_bias = 0.5 * yaw_error  # proportional turn factor
    # Limit the turn bias to avoid extreme angles
    turn_bias = max(-0.2, min(0.2, turn_bias))

    # Update leg joint targets according to trot phase
    if phase < 0.5:
        # Group A swinging, Group B on ground
        swing_phase = phase / 0.5  # [0,1] progress for group A swing
        # Group A (swing phase: move forward and up)
        for idx in groupA:
            hip_offset = (swing_phase * 2 - 1) * (step_length / 2)    # from -half to +half
            hip_target = neutral_hip + hip_offset
            knee_target = neutral_knee + knee_lift * math.sin(math.pi * swing_phase)
            # Apply turning bias: adjust hip target for left vs right leg
            if idx in (0, 2):  # left-side legs (lf=0 or lb=2)
                hip_target -= turn_bias
            else:              # right-side legs (rf=1 or rb=3)
                hip_target += turn_bias
            p.setJointMotorControl2(robot_id, hip_indices[idx], p.POSITION_CONTROL, hip_target, force=50)
            p.setJointMotorControl2(robot_id, knee_indices[idx], p.POSITION_CONTROL, knee_target, force=50)
        # Group B (stance phase: leg on ground, pushing backward)
        stance_phase = swing_phase  # same fraction for opposite group stance
        for idx in groupB:
            hip_offset = (1 - stance_phase * 2) * (step_length / 2)   # from +half back to -half
            hip_target = neutral_hip + hip_offset
            knee_target = neutral_knee  # keep knee steady on ground
            if idx in (0, 2):  # left side leg
                hip_target -= turn_bias
            else:              # right side leg
                hip_target += turn_bias
            p.setJointMotorControl2(robot_id, hip_indices[idx], p.POSITION_CONTROL, hip_target, force=50)
            p.setJointMotorControl2(robot_id, knee_indices[idx], p.POSITION_CONTROL, knee_target, force=50)
    else:
        # Group B swinging, Group A in stance
        swing_phase = (phase - 0.5) / 0.5  # [0,1] for group B swing
        # Group B (swing)
        for idx in groupB:
            hip_offset = (swing_phase * 2 - 1) * (step_length / 2)
            hip_target = neutral_hip + hip_offset
            knee_target = neutral_knee + knee_lift * math.sin(math.pi * swing_phase)
            if idx in (0, 2):  # left side
                hip_target -= turn_bias
            else:              # right side
                hip_target += turn_bias
            p.setJointMotorControl2(robot_id, hip_indices[idx], p.POSITION_CONTROL, hip_target, force=50)
            p.setJointMotorControl2(robot_id, knee_indices[idx], p.POSITION_CONTROL, knee_target, force=50)
        # Group A (stance)
        stance_phase = swing_phase
        for idx in groupA:
            hip_offset = (1 - stance_phase * 2) * (step_length / 2)
            hip_target = neutral_hip + hip_offset
            knee_target = neutral_knee
            if idx in (0, 2):  # left side
                hip_target -= turn_bias
            else:              # right side
                hip_target += turn_bias
            p.setJointMotorControl2(robot_id, hip_indices[idx], p.POSITION_CONTROL, hip_target, force=50)
            p.setJointMotorControl2(robot_id, knee_indices[idx], p.POSITION_CONTROL, knee_target, force=50)
    # Step the simulation forward and advance the gait phase

    # Display synthetic RGB camera from robot's camera_link (if exists)
    if 'camera_link' in joint_names:
        cam_link = joint_names.index('camera_link')
        link_state = p.getLinkState(robot_id, cam_link)
        cam_pos = np.array(link_state[0])
        cam_orn = link_state[1]
        rot_mat = np.array(p.getMatrixFromQuaternion(cam_orn)).reshape(3, 3)
        forward = rot_mat @ np.array([1, 0, 0])
        up = rot_mat @ np.array([0, 0, 1])
        target = cam_pos + forward * 1.0
        view_matrix = p.computeViewMatrix(cam_pos.tolist(), target.tolist(), up.tolist())
        proj_matrix = p.computeProjectionMatrixFOV(fov=60, aspect=1.0, nearVal=0.1, farVal=3.0)
        _, _, rgb_img, _, _ = p.getCameraImage(width=160, height=120, viewMatrix=view_matrix, 
                                            projectionMatrix=proj_matrix, renderer=p.ER_TINY_RENDERER)
    # Optional: Save or log the rgb_img here
    p.stepSimulation()

    phase += gait_freq * dt
    if phase >= 1.0:
        phase -= 1.0
    # Sleep to keep the simulation running in real time
    time.sleep(dt)

# Disconnect from the simulation when done
p.disconnect()
