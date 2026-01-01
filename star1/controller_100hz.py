#!/usr/bin/env python3
from __future__ import annotations
import time
import threading
from collections import deque
from typing import Optional

import numpy as np
import onnxruntime as ort
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState, Imu
from std_msgs.msg import Float64MultiArray
from xbot_common_interfaces.msg import HybridJointCommand

# ───────────────────────── Constants ───────────────────────── #
N_ARM_JOINTS        = 14
N_NECK_JOINTS       = 2
N_WAIST_JOINTS      = 3
N_LEG_JOINTS        = 12
N_HAND_JOINTIS      = 24
N_CONTROLLED_JOINTS = N_LEG_JOINTS
N_UNCONTROLLED_JOINTS = N_ARM_JOINTS + N_NECK_JOINTS + N_WAIST_JOINTS
N_JOINTS            = N_UNCONTROLLED_JOINTS + N_CONTROLLED_JOINTS + N_HAND_JOINTIS

CONTROL_FREQUENCY   = 100 

INITIAL_TIME  = 100   # ticks
STARTUP_TIME  = 600
RUN_TIME      = 1500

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

# ───────────────────────── ROS 2 Node (100Hz) ───────────────────────── #
class PyController100Hz(Node):
    def __init__(self) -> None:
        super().__init__("py_controller_100hz")

        # Subscriptions
        self.create_subscription(Imu, "/imu_broadcaster/imu", self._imu_cb,  10)
        self.create_subscription(JointState, "/joint_states", self._motor_cb, 10)
        self.create_subscription(Float64MultiArray, "/py_controller/actions_cmd", self._actions_cb, 1)

        # Publisher
        self._pub = self.create_publisher(HybridJointCommand, "/hybrid_body_controller/commands", 1)

        # Shared state guarded by mutex
        self._imu_msg:   Optional[Imu]        = None
        self._motor_msg: Optional[JointState] = None
        self._joint_pos: Optional[np.array]   = None
        self._joint_vel: Optional[np.array]   = None
        self._actions_buf: np.ndarray         = Cfg.robot_config.default_joint_angles.copy()
        self._mtx = threading.Lock()

        # Control buffers
        self._tick              = 0
        self._pos_des:  np.ndarray = np.zeros(N_JOINTS)
        self._vel_des:  np.ndarray = np.zeros(N_JOINTS)
        self._kp:       np.ndarray = np.zeros(N_JOINTS)
        self._kd:       np.ndarray = np.zeros(N_JOINTS)
        self._torque:   np.ndarray = np.zeros(N_JOINTS)
        self._init_pos: np.ndarray = np.zeros(N_JOINTS)

        # lower-body RL
        self.policy = ort.InferenceSession('/root/lilith/hato/policy_star1_locomotion.onnx')
        self.lowerlimb_action = np.zeros((Cfg.env.num_actions), dtype=np.double)
        self.hidden_state = np.zeros((1, 1, 640), dtype=np.double)
        self.hist_obs = deque()

        # Dry run NN
        for _ in range(10):
            st = time.time()
            input_names = [inp.name for inp in self.policy.get_inputs()]
            policy_input = np.random.rand(1, Cfg.env.num_observations).astype(np.float32)
            hidden_state = np.random.rand(1, 1, 640).astype(np.float32)
            self.policy.run(None, {
                input_names[0]: policy_input,
                input_names[1]: hidden_state
            })
            ed = time.time()
            print(ed - st)

        # start 100Hz loop
        self._fast_thread = threading.Thread(target=self._fast_loop, daemon=True)
        self._fast_thread.start()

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

    def _actions_cb(self, msg: Float64MultiArray) -> None:
        data = np.asarray(msg.data, dtype=np.float64)
        if data.size >= N_JOINTS + 4:
            with self._mtx:
                self._actions_buf = data[:N_JOINTS].copy()
                cmd.vx  = float(data[N_JOINTS + 0])
                cmd.vy = float(data[N_JOINTS + 1])
                cmd.dyaw= float(data[N_JOINTS + 2])
                cmd.move= int(data[N_JOINTS + 3])

    # 100Hz loop
    def _fast_loop(self) -> None:
        period = 1.0 / CONTROL_FREQUENCY
        while rclpy.ok():
            t0 = time.perf_counter()
            with self._mtx:
                imu = self._imu_msg
                mot = self._motor_msg
                joint_pos = self._joint_pos
                joint_vel = self._joint_vel
                actions = self._actions_buf

            if imu is None or mot is None or joint_pos is None or joint_vel is None or len(mot.name) < N_JOINTS:
                self._safe_reset()
                elapsed = time.perf_counter() - t0
                if elapsed < period:
                    time.sleep(period - elapsed)
                continue

            self._step(imu, joint_pos, joint_vel, actions)

            elapsed = time.perf_counter() - t0
            if elapsed < period:
                time.sleep(period - elapsed)

    # ────────────────── Controller core (one tick) ────────────────── #
    def _quaternion_to_euler_array(self, quat: np.array):
        x, y, z, w = quat
        t0 = +2.0 * (w * x + y * z)
        t1 = +1.0 - 2.0 * (x * x + y * y)
        roll_x = np.arctan2(t0, t1)
        t2 = +2.0 * (w * y - z * x)
        t2 = np.clip(t2, -1.0, 1.0)
        pitch_y = np.arcsin(t2)
        t3 = +2.0 * (w * z + x * y)
        t4 = +1.0 - 2.0 * (y * y + z * z)
        yaw_z = np.arctan2(t3, t4)
        return np.array([roll_x, pitch_y, yaw_z])

    def _step(self, imu: Imu, joint_pos: np.array, joint_vel: np.array, actions) -> None:
        self._tick += 1
        if self._tick % 100 == 0:
            print("Current Tick:", self._tick)

        # Fix IMU Info
        euler_ang = self._quaternion_to_euler_array(np.array([imu.orientation.x,
                                                              imu.orientation.y,
                                                              imu.orientation.z,
                                                              imu.orientation.w], dtype=np.float64))
        euler_ang[1] *= -1
        euler_ang[2] *= -1
        ang_vel = np.array([imu.angular_velocity.x,
                            imu.angular_velocity.y,
                            imu.angular_velocity.z], dtype=np.float64)

        # Stand-up & initial phase (no RL)
        if self._tick < RUN_TIME:
            if self._tick < INITIAL_TIME:
                self._kd.fill(50.0)
                self._init_pos[:] = joint_pos
            elif self._tick <= STARTUP_TIME:
                self._kp.fill(400.0)
                self._kd.fill(10.0)
                alpha = np.clip((self._tick - INITIAL_TIME) /
                                (STARTUP_TIME - INITIAL_TIME), 0.0, 1.0)
                self._pos_des[:] = self._init_pos + alpha * (Cfg.robot_config.default_joint_angles - self._init_pos)
            else:
                self._kp.fill(400.0)
                self._kd.fill(10.0)
                self._pos_des[:] = Cfg.robot_config.default_joint_angles
            self._publish_command()
            return

        phase = 2.0 * np.pi * self._tick / CONTROL_FREQUENCY / cmd.cycle_time
        obs = np.zeros([1, Cfg.env.num_single_obs], dtype=np.float32)

        obs[0, 0] = np.sin(phase)
        obs[0, 1] = np.cos(phase)
        if cmd.vx >= 0:
            obs[0, 2] = cmd.move * cmd.vx * Cfg.normalization.obs_scales.forward
        else:
            obs[0, 2] = cmd.move * cmd.vx * Cfg.normalization.obs_scales.backward
        obs[0, 3] = -cmd.move * cmd.vy * Cfg.normalization.obs_scales.lateral
        obs[0, 4] = -cmd.move * cmd.dyaw * Cfg.normalization.obs_scales.turning
        obs[0, 5:17] = (joint_pos[-12 - 24:-24] - Cfg.robot_config.default_joint_angles[-12 - 24:-24]) * \
                       Cfg.normalization.obs_scales.dof_pos
        obs[0, 17:29] = joint_vel[-12 - 24:-24] * Cfg.normalization.obs_scales.dof_vel
        obs[0, 29:41] = self.lowerlimb_action
        obs[0, 41:44] = ang_vel
        obs[0, 44:47] = euler_ang
        obs[0, 47] = 0.8
        obs[0, 48] = 1 - cmd.move

        obs = np.clip(obs, -Cfg.normalization.clip_observations, Cfg.normalization.clip_observations)

        self.hist_obs.append(obs)
        if len(self.hist_obs) > Cfg.env.history_memory:
            self.hist_obs.popleft()
        if len(self.hist_obs) >= Cfg.env.history_memory:
            policy_input = np.hstack((self.hist_obs[0], self.hist_obs[-1]))
        else:
            policy_input = np.hstack((obs, obs))

        policy_input = policy_input.astype(np.float32, copy=False)
        self.hidden_state = self.hidden_state.astype(np.float32, copy=False)

        input_names = [inp.name for inp in self.policy.get_inputs()]
        outputs = self.policy.run(None, {
            input_names[0]: policy_input,
            input_names[1]: self.hidden_state
        })
        self.lowerlimb_action, self.hidden_state = outputs[0][0], outputs[1]
        self.lowerlimb_action = np.clip(self.lowerlimb_action,
                                        -Cfg.normalization.clip_actions,
                                        Cfg.normalization.clip_actions)

        self._pos_des = actions.copy()
        self._pos_des[-12 - 24:-24] = self.lowerlimb_action * Cfg.control.action_scale + \
                                      Cfg.robot_config.default_joint_angles[-12 - 24:-24]

        self._kp = np.array([300, 300, 300, 300, 300, 300, 300,
                             300, 300,
                             300, 300, 300, 300, 300, 300, 300,
                             800, 800, 800,
                             260, 200, 400, 400, 38, 38,
                             260, 200, 400, 400, 38, 38,
                             100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100,
                             100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100
                            ], dtype=np.float64)
        self._kd = np.array([50, 50, 50, 50, 50, 50, 50,
                             50, 50,
                             50, 50, 50, 50, 50, 50, 50,
                             40, 40, 40,
                             20, 10, 30, 30, 12, 12,
                             20, 10, 30, 30, 12, 12,
                             0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                             0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
                            ], dtype=np.float64)

        self._publish_command()

    # ─────────────────── Helper: reset PD targets ─────────────────── #
    def _safe_reset(self) -> None:
        self._pos_des.fill(0.0)
        self._vel_des.fill(0.0)
        self._kp.fill(0.0)
        self._kd.fill(0.0)
        self._torque.fill(0.0)

    # ─────────────── publish ─────────────── #
    def _publish_command(self) -> None:
        # Hand Setting
        self._kp[N_JOINTS - N_HAND_JOINTIS:] = 100
        self._kd[N_JOINTS - N_HAND_JOINTIS:] = 0
        self._torque[N_JOINTS - N_HAND_JOINTIS:] = 300

        cmd_msg = HybridJointCommand()
        cmd_msg.header.stamp = self.get_clock().now().to_msg()
        cmd_msg.joint_name = Cfg.robot_config.joint_names
        cmd_msg.position = self._pos_des.tolist()
        cmd_msg.velocity = self._vel_des.tolist()
        cmd_msg.feedforward = self._torque.tolist()
        cmd_msg.kp = self._kp.tolist()
        cmd_msg.kd = self._kd.tolist()
        self._pub.publish(cmd_msg)

# ─────────────────────────── Entry-point ─────────────────────────── #
def main() -> None:
    rclpy.init()
    node = PyController100Hz()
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

