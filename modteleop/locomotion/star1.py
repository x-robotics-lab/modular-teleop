import math
import numpy as np
import onnxruntime as ort
from collections import deque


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

        kps = np.array([
            300, 300, 300, 300, 300, 300, 300,
            300, 300,
            300, 300, 300, 300, 300, 300, 300,
            300, 300, 300,
            250, 200, 400, 400, 40, 40,
            250, 200, 400, 400, 40, 40,
            50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50,
            50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50
        ], dtype=np.double)

        kds = np.array([
            20, 20, 20, 20, 20, 20, 20,
            50, 50,
            20, 20, 20, 20, 20, 20, 20,
            50, 50, 50,
            20, 10, 20, 20, 10, 10,
            20, 10, 20, 20, 10, 10,
            5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
            5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5
        ], dtype=np.double)

        default_joint_angles = np.array([
            0, 0, 0.2, -0.4, 0.2, 0,
            0, 0, 0.2, -0.4, 0.2, 0
        ], dtype=np.double)

        tau_limit = np.array([
            110, 110, 110, 110, 35, 35, 35,
            35, 35,
            110, 110, 110, 110, 35, 35, 35,
            220, 220, 110,
            255, 100, 400, 400, 100, 100,
            255, 100, 400, 400, 100, 100,
            50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50,
            50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50
        ], dtype=np.double)

    class control:
        # action scale: target angle = actionScale * action + defaultAngle
        action_scale = 0.25


class LocomotionAgent:
    def __init__(self):
        self.config = Cfg()
        self.hist_obs = deque()
        self.hidden_state = np.zeros((1, 1, 640), dtype=np.double)
        self.policy = ort.InferenceSession('policy_star1_locomotion.onnx')
        self.action = np.zeros((self.config.env.num_actions), dtype=np.double)
        self.input_names = ['input', 'hidden_state']

    def act(self, obs_dict):
        q = obs_dict['q']
        dq = obs_dict['dq']
        quat = obs_dict['quat']
        phase_count = obs_dict['phase_count']
        cmd = obs_dict['cmd']
        omega = obs_dict['omega']

        obs = np.zeros([1, self.config.env.num_single_obs], dtype=np.float32)
        eu_ang = quaternion_to_euler_array(quat)
        # eu_ang[eu_ang > math.pi] -= 2 * math.pi

        obs[0, 0] = math.sin(2 * math.pi * phase_count * self.config.sim_config.dt / cmd.cycle_time)
        obs[0, 1] = math.cos(2 * math.pi * phase_count * self.config.sim_config.dt / cmd.cycle_time)
        if cmd.vx >= 0:
            obs[0, 2] = (1 - cmd.move) * cmd.vx * self.config.normalization.obs_scales.forward
        else:
            obs[0, 2] = (1 - cmd.move) * cmd.vx * self.config.normalization.obs_scales.backward
        obs[0, 3] = -(1 - cmd.move) * cmd.vy * self.config.normalization.obs_scales.lateral
        obs[0, 4] = -(1 - cmd.move) * cmd.dyaw * self.config.normalization.obs_scales.turning
        obs[0, 5:17] = (q[-12 - 24:-24] - self.config.robot_config.default_joint_angles) * self.config.normalization.obs_scales.dof_pos
        obs[0, 17:29] = dq[-12 - 24:-24] * self.config.normalization.obs_scales.dof_vel
        obs[0, 29:41] = self.action
        obs[0, 41:44] = omega
        obs[0, 44:47] = eu_ang
        obs[0, 47] = 0.8
        obs[0, 48] = cmd.move

        obs = np.clip(obs, -self.config.normalization.clip_observations, self.config.normalization.clip_observations)

        self.hist_obs.append(obs)
        if len(self.hist_obs) > self.config.env.history_memory:
            self.hist_obs.popleft()

        if len(self.hist_obs) >= self.config.env.history_memory:
            policy_input = np.hstack((self.hist_obs[0], self.hist_obs[-1]))
        else:
            policy_input = np.hstack((obs, obs))

        policy_input = policy_input.astype(np.float32, copy=False)
        self.hidden_state = self.hidden_state.astype(np.float32, copy=False)

        outputs = self.policy.run(None, {
            self.input_names[0]: policy_input,
            self.input_names[1]: self.hidden_state
        })

        self.action, self.hidden_state = outputs[0][0], outputs[1]
        target = self.action * self.config.control.action_scale + self.config.robot_config.default_joint_angles
        return target
