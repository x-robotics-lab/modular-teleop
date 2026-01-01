"""
Usage: python tools/run_sim_teleop_gr1.py
"""

import sys
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, "./")
import time
import pickle
from typing import Literal
from glob import glob
import mujoco
import mujoco.viewer
import numpy as np


def sin_head(t):
    # 3-dim action, rpy
    yaw = 0.2 * np.sin(0.1 * np.pi * t)
    return np.array([0, 0, yaw])


def head_track_palm(
    model,
    data,
    hand_side: Literal["left", "right"],
    palm_position_wrt_hand: np.ndarray = np.array([0.0, 0.0, 0.0]),
):
    """
    Calculate head rotation angles to point towards the specified palm center.

    Returns pitch, roll, yaw to match GR1 joint ordering.

    Args:
        model: MjModel instance
        data: MjData instance
        hand_side: Which hand to track ("left" or "right")
        local_offset: Offset vector in hand's local frame, default moves 7cm along hand's z-axis

    Returns:
        np.ndarray: head (pitch, roll, yaw), in radians.
    """
    # Get position of head end-effector (after yaw joint) in world coordinates.
    # import IPython
    # IPython.embed()
    # head_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "link_head_yaw")
    # head_pos = data.xpos[head_id]
    head_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'head_red_ball')
    head_pos = data.geom_xpos[head_id]

    # Get hand position and orientation based on side.
    hand_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'right_red_ball')
    hand_pos = data.geom_xpos[hand_id]
    hand_rot = data.geom_xmat[hand_id].reshape(3, 3)

    # Transform offset to world frame.
    world_offset = hand_rot @ np.asarray(palm_position_wrt_hand)
    palm_pos = hand_pos + world_offset

    # Calculate relative position vector in world frame.
    rel_pos = palm_pos - head_pos

    # Get joint IDs and their limits.
    pitch_joint_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, "joint_head_pitch"
    )
    roll_joint_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, "joint_head_roll"
    )
    yaw_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "joint_head_yaw")

    # Usual Euler angles calculation.
    xy_dist = np.sqrt(rel_pos[0] ** 2 + rel_pos[1] ** 2)
    pitch = np.arctan2(
        -rel_pos[2], xy_dist
    )  # Negative because positive pitch looks down
    pitch = np.clip(
        pitch, model.jnt_range[pitch_joint_id][0], model.jnt_range[pitch_joint_id][1]
    )
    roll = 0.0
    roll = np.clip(
        roll, model.jnt_range[roll_joint_id][0], model.jnt_range[roll_joint_id][1]
    )
    yaw = np.arctan2(rel_pos[1], rel_pos[0])
    yaw = np.clip(
        yaw, model.jnt_range[yaw_joint_id][0], model.jnt_range[yaw_joint_id][1]
    )
    return np.array([pitch, roll, yaw])


model = mujoco.MjModel.from_xml_path("assets/gr1t2.xml")
model.opt.gravity[:] = 0.0  # Set gravity to zero in all three axes
data = mujoco.MjData(model)
data.qpos[-4 - 7] = -0.9
data.qpos[-4] = -0.9

# create the viewer object - using official mujoco.viewer instead
viewer = mujoco.viewer.launch_passive(model, data)

# simulate and render
trajs = np.load("traj_right.npy")

# traj_names = sorted(glob('./data/blue_plate_place_20hz/train/250109_175603/*.pkl'))
# trajs2 = []
# traj_imus = []
# for tn in traj_names:
#     with open(tn, 'rb') as f:
#         A = pickle.load(f)
#     trajs2.append(A['states'])
#     traj_imus.append(A['base_imu'])
# trajs2 = np.stack(trajs2)
# traj_imus = np.stack(traj_imus)

try:
    while viewer.is_running():
        for i in range(trajs.shape[0]):
            time.sleep(0.05)
            data.qpos = trajs[i][7:]
            # r = R.from_euler('xyz', list(traj_imus[i]))
            # quat = r.as_quat()  # [x, y, z, w]
            # data.qpos[3] = quat[3]
            # data.qpos[4:7] = quat[0:3]
            # data.qpos[22:25] = sin_head(i)
            data.qpos[15:18] = head_track_palm(model, data, hand_side="right")
            mujoco.mj_step(model, data)
            # Sync the viewer - different from mujoco_viewer
            viewer.sync()
finally:
    # Be sure to close the viewer properly
    viewer.close()
