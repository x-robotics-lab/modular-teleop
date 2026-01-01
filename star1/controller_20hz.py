#!/usr/bin/env python3
from __future__ import annotations
import os
import pickle
import threading
import time
from collections import deque
from typing import Optional
from glob import glob
from envs.camera_star1 import Camera
from pynput import keyboard

import cv2
from datetime import datetime
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState, Imu
from std_msgs.msg import Float64MultiArray

import sys
sys.path.insert(0, "//")
from agents.quest_agent import DualArmQuestAgent

# ───────────────────────── Constants ───────────────────────── #
N_ARM_JOINTS        = 14
N_NECK_JOINTS       = 2
N_WAIST_JOINTS      = 3
N_LEG_JOINTS        = 12
N_HAND_JOINTIS      = 24
N_CONTROLLED_JOINTS = N_LEG_JOINTS
N_UNCONTROLLED_JOINTS = N_ARM_JOINTS + N_NECK_JOINTS + N_WAIST_JOINTS
N_JOINTS            = N_UNCONTROLLED_JOINTS + N_CONTROLLED_JOINTS + N_HAND_JOINTIS

CONTROL_LOOP_HZ     = 20 

INITIAL_TIME  = 100   # ticks
STARTUP_TIME  = 600
RUN_TIME      = 1500

trigger_state = {"l": False, "r": False}

def listen_key(key):
    global trigger_state
    try:
        trigger_state[key.char] = True
    except:
        pass

def reset_key(key):
    global trigger_state
    try:
        trigger_state[key.char] = False
    except:
        pass

listener = keyboard.Listener(on_press=listen_key)
listener2 = keyboard.Listener(on_release=reset_key)
listener.start()
listener2.start()

def save(cache_name, obs_dict):
    os.makedirs(cache_name, exist_ok=True)
    fn = obs_dict['t_name']
    fn = os.path.join(cache_name, fn)
    vis_image = np.concatenate([
        obs_dict["head_image"],
    ], axis=1)
    cv2.imwrite(fn + ".jpg", vis_image)
    with open(fn + ".pkl", "wb") as f:
        pickle.dump(obs_dict, f)
    print(f"Saving {fn}")

class cmd:
    move = 1
    vx = 0.0
    vy = 0.0
    dyaw = 0.0
    cycle_time = 0.9

class Cfg:
    class env:
        frame_stack = 2
        history_memory = 30
        num_joints = 55
        num_single_obs = 49
        num_observations = num_single_obs * frame_stack
        num_actions = 12
    class sim_config:
        mujoco_model_path = 'assets/star1/l3_new.xml'
        sim_duration = 60.0
        dt = 0.001
        decimation = 10
    class normalization:
        class obs_scales:
            forward = 1.2
            backward = 0.6
            lateral = 0.3
            turning = 0.3
            dof_pos = 1.0
            dof_vel = 0.1
        clip_observations = 18.
        clip_actions = 18.
    class robot_config:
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
            'left_hand_thumb_bend_joint',
            'left_hand_thumb_rota_joint1',
            'left_hand_thumb_rota_joint2',
            'left_hand_index_bend_joint',
            'left_hand_index_joint1',
            'left_hand_index_joint2',
            'left_hand_mid_joint1',
            'left_hand_mid_joint2',
            'left_hand_ring_joint1',
            'left_hand_ring_joint2',
            'left_hand_pinky_joint1',
            'left_hand_pinky_joint2',
            'right_hand_thumb_bend_joint',
            'right_hand_thumb_rota_joint1',
            'right_hand_thumb_rota_joint2',
            'right_hand_index_bend_joint',
            'right_hand_index_joint1',
            'right_hand_index_joint2',
            'right_hand_mid_joint1',
            'right_hand_mid_joint2',
            'right_hand_ring_joint1',
            'right_hand_ring_joint2',
            'right_hand_pinky_joint1',
            'right_hand_pinky_joint2'
        ]
        kps = np.array([300, 300, 300, 300, 300, 300, 300,
                        300, 300,
                        300, 300, 300, 300, 300, 300, 300,
                        300, 300, 300,
                        250, 200, 400, 400, 40, 40,
                        250, 200, 400, 400, 40, 40,
                        50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50,
                        50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50
                        ], dtype=np.double)
        kds = np.array([20, 20, 20, 20, 20, 20, 20,
                        50, 50,
                        20, 20, 20, 20, 20, 20, 20,
                        50, 50, 50,
                        20, 10, 20, 20, 10, 10,
                        20, 10, 20, 20, 10, 10,
                        5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
                        5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5
                        ], dtype=np.double)
        default_joint_angles = np.array([0, 0, 0, -0.5, 0, 0, 0,
                                         0, 0,
                                         0, 0, 0, -0.5, 0, 0, 0,
                                         0, 0, 0,
                                         0, 0, 0.2, -0.4, 0.2, 0,
                                         0, 0, 0.2, -0.4, 0.2, 0,
                                         0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                         0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
                                        ], dtype=np.float64)
        tau_limit = np.array([110, 110, 110, 110, 35, 35, 35,
                              35, 35,
                              110, 110, 110, 110, 35, 35, 35,
                              220, 220, 110,
                              255, 100, 400, 400, 100, 100,
                              255, 100, 400, 400, 100, 100,
                              50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50,
                              50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50
                             ], dtype=np.double)
        neck_min = np.array([-0.80, 0.00], dtype=np.float64)
        neck_max = np.array([0.80, 0.58], dtype=np.float64)
        hand_min = np.zeros((N_HAND_JOINTIS), dtype=np.float64)
        hand_max = np.array([1.78, 1.00, 1.00,
                             0.00, 1.90, 1.93,
                             1.89, 1.87,
                             1.91, 1.93,
                             1.89, 1.93,
                             1.78, 1.00, 1.00,
                             0.00, 1.90, 1.93,
                             1.89, 1.87,
                             1.91, 1.93,
                             1.89, 1.93], dtype=np.float64)
    class control:
        action_scale = 0.25

# ───────────────────────── ROS 2 Node (20Hz) ───────────────────────── #
class PyController20Hz(Node):
    def __init__(self) -> None:
        super().__init__("py_controller_20hz")

        # Subscriptions
        self.create_subscription(Imu, "/imu_broadcaster/imu", self._imu_cb,  10)
        self.create_subscription(JointState, "/joint_states", self._motor_cb, 10)

        # Publisher: actions + cmd
        self._actions_pub = self.create_publisher(Float64MultiArray, "/py_controller/actions_cmd", 1)

        # Shared state guarded by mutex
        self._imu_msg:   Optional[Imu]        = None
        self._motor_msg: Optional[JointState] = None
        self._joint_pos: Optional[np.array]   = None
        self._joint_vel: Optional[np.array]   = None
        self._mtx = threading.Lock()

        # teleop
        self.agent = DualArmQuestAgent(robot_type="STAR1")

        # data collection
        self.task_name = 'data/250911_locomanip_wiping/'
        self.cache_name = os.path.join(self.task_name, datetime.now().strftime("%y%m%d_%H%M%S"))
        num_trajs = len(glob(self.task_name + '/25*/'))
        print(f"Collected Trajs: {num_trajs}")
        self.camera_client = Camera()

        self.save_data = True
        self.obs_dict_list = []

        # start 20Hz loop
        self._ctrl_thread = threading.Thread(target=self._control_loop, daemon=True)
        self._ctrl_thread.start()

    # Callbacks
    def _imu_cb(self, msg: Imu) -> None:
        with self._mtx:
            self._imu_msg = msg

    def _motor_cb(self, msg: JointState) -> None:
        with self._mtx:
            self._motor_msg = msg
            if len(msg.name) >= N_JOINTS:
                self._joint_pos = np.zeros(N_JOINTS, dtype=np.float64)
                self._joint_vel = np.zeros(N_JOINTS, dtype=np.float64)
                for i in range(N_JOINTS):
                    idx = msg.name.index(Cfg.robot_config.joint_names[i])
                    self._joint_pos[i] = msg.position[idx]
                    self._joint_vel[i] = msg.velocity[idx]

    # Main 20Hz loop
    def _control_loop(self) -> None:
        period = 1.0 / CONTROL_LOOP_HZ
        i = 0
        trigger_save_data = False
        _step_t = time.time()

        cnt = 0
        init_pos = None
        while rclpy.ok():
            if trigger_state["r"]:
                trigger_save_data = True

            t_start = time.perf_counter()
            with self._mtx:
                imu = self._imu_msg
                mot = self._motor_msg
                joint_pos = self._joint_pos
                joint_vel = self._joint_vel

            if imu is None or mot is None or joint_pos is None or joint_vel is None:
                time.sleep(period)
                continue

            if init_pos is None:
                init_pos = joint_pos

            if cnt < 50:
                if cnt % 10 == 0:
                    print(cnt)
                actions = (cnt / 50) * Cfg.robot_config.default_joint_angles.copy() + (1 - cnt / 50) * init_pos
                msg = Float64MultiArray()
                payload = np.zeros(N_JOINTS + 4, dtype=np.float64)
                payload[:N_JOINTS] = actions
                payload[N_JOINTS + 0] = 0
                payload[N_JOINTS + 1] = 0
                payload[N_JOINTS + 2] = 0
                payload[N_JOINTS + 3] = 0
                msg.data = payload.tolist()
                self._actions_pub.publish(msg)
                cnt += 1
                time.sleep(0.05)
                continue

            qpos = np.array([
                0, 0, 0,
                1, 0, 0, 0,
                0, 0,
                0, 0, 0, -0.5, 0, 0, 0,
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                0, 0, 0, -0.5, 0, 0, 0,
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                0, 0, 0,
                0, 0, 0.2, -0.4, 0.2, 0,
                0, 0, 0.2, -0.4, 0.2, 0
            ])
            qpos[9:16] = joint_pos[:7]
            qpos[28:35] = joint_pos[9:16]
            obs = {"qpos": qpos}

            arm_hand_actions, head_actions, waist_actions, forward, crab_left, crab_right = self.agent.act(obs)

            actions = Cfg.robot_config.default_joint_angles.copy()
            # head
            actions[7] = head_actions[0]
            actions[8] = head_actions[1]
            # arms
            actions[:7] = arm_hand_actions[:7]
            actions[9:16] = arm_hand_actions[13:20]
            # fine fingers
            actions[-20:-12] = (Cfg.robot_config.hand_max[-24 + 4: -12] - Cfg.robot_config.hand_min[-24 + 4: -12]) * arm_hand_actions[7] + Cfg.robot_config.hand_min[-24 + 4: -12]
            actions[-24] = (Cfg.robot_config.hand_max[-24] - Cfg.robot_config.hand_min[-24]) * arm_hand_actions[12] + Cfg.robot_config.hand_min[-24]
            actions[-23:-21] = (Cfg.robot_config.hand_max[-23:-21] - Cfg.robot_config.hand_min[-23:-21]) * arm_hand_actions[11] + Cfg.robot_config.hand_min[-23:-21]
            # power grasping
            actions[-12 + 4:] = (Cfg.robot_config.hand_max[-12 + 4:] - Cfg.robot_config.hand_min[-12 + 4:]) * arm_hand_actions[20] + Cfg.robot_config.hand_min[-12 + 4:]
            actions[-12] = (Cfg.robot_config.hand_max[-12] - Cfg.robot_config.hand_min[-12]) * arm_hand_actions[25] + Cfg.robot_config.hand_min[-12]
            actions[-11:-9] = (Cfg.robot_config.hand_max[-11:-9] - Cfg.robot_config.hand_min[-11:-9]) * arm_hand_actions[24] + Cfg.robot_config.hand_min[-11:-9]

            # clamp and set cmd
            cmd.vx = np.clip(forward[0], a_min=-0.3, a_max=0.1)
            cmd.vy = 0
            if crab_left:
                cmd.vy = -0.3
            if crab_right:
                cmd.vy = 0.3
            cmd.dyaw = np.clip(forward[1], a_min=-0.5, a_max=0.5)
            cmd.move = 1 if (abs(cmd.vx) + abs(cmd.vy) + abs(cmd.dyaw) > 0.1) else 0

            # data collection
            if i == 0:
                last_arm_hand_actions = arm_hand_actions.copy()
            if self.save_data and trigger_save_data:
                head_image, head_depth = self.camera_client.get_image()
                timestamp_name = datetime.now().isoformat().replace(":", "-").replace(".", "-")
                self.obs_dict_list.append({
                    "states": joint_pos,
                    "joint_vel": joint_vel,
                    "base_imu": imu,
                    "actions": arm_hand_actions,
                    "head_actions": head_actions,
                    "waist_actions": waist_actions,
                    "last_actions": last_arm_hand_actions,
                    "timestamp": time.time(),
                    "t_name": timestamp_name,
                    "head_image": head_image,
                    "head_depth": head_depth,
                    "cmd": np.array([cmd.vx, cmd.vy, cmd.dyaw, cmd.move])
                })
            last_arm_hand_actions = arm_hand_actions.copy()

            if i % 5 == 0:
                print(f'{len(self.obs_dict_list)} | control loop(20Hz) period: {time.time() - _step_t:.3f}s')
            _step_t = time.time()
            i += 1

            # Publish actions + cmd (Float64MultiArray)
            msg = Float64MultiArray()
            payload = np.zeros(N_JOINTS + 4, dtype=np.float64)
            payload[:N_JOINTS] = actions
            payload[N_JOINTS + 0] = cmd.vx
            payload[N_JOINTS + 1] = cmd.vy
            payload[N_JOINTS + 2] = cmd.dyaw
            payload[N_JOINTS + 3] = float(cmd.move)
            msg.data = payload.tolist()
            self._actions_pub.publish(msg)

            # timing
            elapsed = time.perf_counter() - t_start
            if elapsed < period:
                time.sleep(period - elapsed)

            if trigger_state["l"]:
                for i_s, obs_dict in enumerate(self.obs_dict_list):
                    print(f"{i_s} / {len(self.obs_dict_list)}")
                    save(self.cache_name, obs_dict)
                trigger_save_data = False
                time.sleep(1.0)


# ─────────────────────────── Entry-point ─────────────────────────── #
def main() -> None:
    rclpy.init()
    node = PyController20Hz()
    executor = rclpy.executors.MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

