"""
Usage: python tools/debug_quest_agent_star1.py
"""
from tqdm import tqdm
from collections import deque
from scipy.spatial.transform import Rotation as R
import onnxruntime as ort
import math
import sys
sys.path.insert(0, './')
import mujoco
import time
# import mujoco.viewer
import mujoco_viewer
from agents.quest_agent import DualArmQuestAgent

import numpy as np


class cmd:
    move = 1
    vx = 0.0
    vy = 0.0
    dyaw = 0.0
    cycle_time = 0.8


def quaternion_to_euler_array(quat):
    # Ensure quaternion is in the correct format [x, y, z, w]
    x, y, z, w = quat

    # Roll (x-axis rotation)
    t0 = +2.0 * (w * x + y * z)
    t1 = +1.0 - 2.0 * (x * x + y * y)
    roll_x = np.arctan2(t0, t1)

    # Pitch (y-axis rotation)
    t2 = +2.0 * (w * y - z * x)
    t2 = np.clip(t2, -1.0, 1.0)
    pitch_y = np.arcsin(t2)

    # Yaw (z-axis rotation)
    t3 = +2.0 * (w * z + x * y)
    t4 = +1.0 - 2.0 * (y * y + z * z)
    yaw_z = np.arctan2(t3, t4)

    # Returns roll, pitch, yaw in a NumPy array in radians
    return np.array([roll_x, pitch_y, yaw_z])

model = mujoco.MjModel.from_xml_path('assets/star1/l3_new.xml')
model.opt.gravity[:] = 0.0  # Set gravity to zero in all three axes
data = mujoco.MjData(model)

# create the viewer object
# viewer = mujoco.viewer.launch_passive(model, data)
viewer = mujoco_viewer.MujocoViewer(model, data)
agent = DualArmQuestAgent(robot_type="STAR1")

ts = np.concatenate([
    np.linspace(-np.pi, np.pi, 201),
    np.linspace(-np.pi, np.pi, 201),
    np.linspace(-np.pi, np.pi, 201),
    np.linspace(-np.pi, np.pi, 201),
])
t = 0

joint_names = [
    'left_shoulder_pitch_joint',
    'left_shoulder_roll_joint',
    'left_arm_yaw_joint',
    'left_elbow_pitch_joint',
    'left_elbow_yaw_joint',
    'left_wrist_pitch_joint',
    'left_wrist_roll_joint',

    'neck_yaw_joint',
    'neck_pitch_joint',

    'right_shoulder_pitch_joint',
    'right_shoulder_roll_joint',
    'right_arm_yaw_joint',
    'right_elbow_pitch_joint',
    'right_elbow_yaw_joint',
    'right_wrist_pitch_joint',
    'right_wrist_roll_joint',

    'waist_pitch_joint',
    'waist_roll_joint',
    'waist_yaw_joint',

    'left_hip_roll_joint',
    'left_hip_yaw_joint',
    'left_hip_pitch_joint',
    'left_knee_joint',
    'left_ankle_pitch_joint',
    'left_ankle_roll_joint',

    'right_hip_roll_joint',
    'right_hip_yaw_joint',
    'right_hip_pitch_joint',
    'right_knee_joint',
    'right_ankle_pitch_joint',
    'right_ankle_roll_joint',


]

# qpos dictionary
# position [0:3]
# orientation [3:7]
# head [7:9] (yaw, pitch) no roll
# left arm [9:16]
# left hand [16:28]
# right arm [28:35]
# right hand [35:]

data.qpos[12] = -0.5

for _ in range(2000):
    # print(_)
    time.sleep(0.02)
    if viewer.is_alive:
        obs = {
            'qpos': data.qpos,
        }

        arm_hand_actions, head_action, waist_actions = agent.act(obs)
        print(data.qpos[9:16], arm_hand_actions[:7])
        data.qpos[9:16] = arm_hand_actions[:7]
        data.qpos[28:35] = arm_hand_actions[13:20]
        t += 1
        mujoco.mj_step(model, data)
        viewer.render()
    else:
        viewer.close()
        break
viewer.close()
exit()

# try:
#     while viewer.is_running():
#         time.sleep(0.002)
#         mujoco.mj_step(model, data)
#         # Sync the viewer - different from mujoco_viewer
#         viewer.sync()
# finally:
#     # Be sure to close the viewer properly
#     viewer.close()
