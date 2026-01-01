import time
import numpy as np
from typing import Literal
from envs.base import RobotEnv
from fourier_grx_client import RobotClient, ControlMode, ControlGroup


init_gains = {
    "position_control_kp": np.array([
        1., 1.02, 1.06, 1.06, 0.51, 0.51,
        1., 1.02, 1.06, 1.06, 0.51, 0.51,
        1.02, 1.02, 1.02,
        0.1, 0.1, 0.1,
        1., 1., 1., 1., 1., 0.1, 0.1,
        1., 1., 1., 1., 1., 0.1, 0.1,
    ]),
    "velocity_control_kp": np.array([
        0.04, 0.03, 0.26, 0.26, 0., 0., 0.04, 0.03, 0.26, 0.26, 0.,
        0., 0.03, 0.03, 0.03, 0.01, 0.01, 0.01, 0., 0., 0., 0.,
        0., 0.01, 0.01, 0., 0., 0., 0., 0., 0.01, 0.01
    ]),
    "velocity_control_ki": np.array([
        0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.,
        0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.]
    ),
    "pd_control_kp": np.array([
        251.62, 362.52, 200., 200., 10.98, 10.98,
        251.62, 362.52, 200., 200., 10.98, 10.98,
        362.52, 362.52, 362.52,
        10., 10., 10.,
        92.85, 92.85, 112.06, 112.06, 112.06, 10., 10.,
        92.85, 92.85, 112.06, 112.06, 112.06, 10., 10.
    ]),
    "pd_control_kd": np.array([
        14.72, 10.08, 11., 11., 0.6, 0.6,
        14.72, 10.08, 11., 11., 0.6, 0.6,
        10.08, 10.08, 10.08, 1., 1., 1.,
        2.58, 2.58, 3.1, 3.1, 3.1, 1., 1.,
        2.58, 2.58, 3.1, 3.1, 3.1, 1., 1.,
    ]),
}


class GR1(RobotEnv):
    def __init__(
        self, rate: int = 50,
        gripper_type: Literal["none", "ability_hand"] = "none",
    ):
        super().__init__(rate)
        self.client = RobotClient(namespace="gr/my_awesome_robot", server_ip="192.168.137.254")
        self.client.enable()
        control_mode = [
            ControlMode.PD, ControlMode.PD, ControlMode.PD, ControlMode.PD, ControlMode.PD, ControlMode.PD,  # left leg
            ControlMode.PD, ControlMode.PD, ControlMode.PD, ControlMode.PD, ControlMode.PD, ControlMode.PD,  # right leg
            ControlMode.PD, ControlMode.PD, ControlMode.PD,  # waist
            ControlMode.PD, ControlMode.PD, ControlMode.PD,  # head
            ControlMode.PD, ControlMode.PD, ControlMode.PD, ControlMode.PD, ControlMode.PD, ControlMode.PD,
            ControlMode.PD,  # left arm
            ControlMode.PD, ControlMode.PD, ControlMode.PD, ControlMode.PD, ControlMode.PD, ControlMode.PD,
            ControlMode.PD,  # right arm
        ]
        self.client.set_control_modes(control_mode)
        self.client.set_gains(
            pd_control_kp=init_gains["pd_control_kp"],
            pd_control_kd=init_gains["pd_control_kd"],
        )
        # connect ability hand
        self.gripper_type = gripper_type
        self.hand_upper = [120, 120, 120, 120, 90, 120]
        self.hand_lower = [10, 10, 10, 10, 10, 10]
        self.hand_joints = [0] * 12
        self.hand_touch = [0] * 60
        if gripper_type == "ability_hand":
            from envs.ability_hand_server import AbilityHandClient, AbilityHandLocal
            # self.hand = AbilityHandClient(port=5555)
            self.hand = AbilityHandLocal()
            hand_actions = [0, 0, 0, 0, 0.5, 0.5, 0, 0, 0, 0, 0.5, 0.5]
            for i in range(10):
                self._control_hand(hand_actions)
                time.sleep(0.02)

        self.default_dof_pos_stand = np.array([
            0.07, 0.0, -0.1, -0.1, 0.0, 0.0,  # left leg (6)
            -0.07, 0.0, -0.1, -0.1, 0.0, 0.0,  # right leg (6)
            0.0, -0.1, 0.0,  # waist (3)
            0.6, 0, 0,  # head (3)
            0.56685759, 0.27324125, 0.08566903, -1.74873004, 0.03957806, 0.00512999, -0.11432972,
            0.56685759, -0.27324125, 0.08566903, -1.74873004, 0.03957806, 0.00512999, -0.11432972,
        ])
        self._slow_action(self.default_dof_pos_stand)
        self.target_position = self.client.joint_positions.copy()

        # left arm suggested mechanical limits
        # [-1.70, -0.30, -2.50, -2.00, -2.60, -0.40, -0.50]
        # [ 1.00,  1.85,  2.50,  1.15,  2.60,  0.50,  0.40]
        # right arm (note the second one is inverted)
        # [-1.70, -1.85, -2.50, -2.00, -2.60, -0.40, -0.50]
        # [ 1.00,  0.30,  2.50,  1.15,  2.60,  0.50,  0.40]

    def get_obs(self):
        pass

    def reset(self):
        body_qpos = self.client.joint_positions
        body_qvel = self.client.joint_velocities
        imu = self.client.imu_angles
        angvel = self.client.imu_angular_velocity
        obs_dict = {
            "joint_pos": body_qpos,
            "joint_vel": body_qvel,
            "base_imu": imu,
            "base_angvel": angvel,
        }
        return obs_dict

    def step(self, actions: np.array, head_actions, waist_actions):
        # target position: 32 dim
        # self.target_position = self.client.joint_positions.copy()
        self.target_position[:18] = self.default_dof_pos_stand[:18]
        num_actions = 14
        if self.gripper_type == "ability_hand":
            num_actions += 12
        assert actions.shape == (num_actions,), f"current action shape {actions.shape} while desired {(num_actions,)}"
        # parse
        if num_actions == 14:
            arm_actions = actions
            hand_actions = None
        elif num_actions == 26:
            arm_actions = np.concatenate([actions[:7], actions[13:20]])
            hand_actions = np.concatenate([actions[7:13], actions[20:26]])
        else:
            raise NotImplementedError
        self._update_arm_actions(arm_actions)
        self._update_waist_actions(waist_actions)
        self._update_head_actions(head_actions)

        if self.gripper_type == "ability_hand":
            self._control_hand(hand_actions)
        self._send_actions()

        body_qpos = self.client.joint_positions
        body_qvel = self.client.joint_velocities
        imu = self.client.imu_angles
        angvel = self.client.imu_angular_velocity
        obs_dict = {
            "joint_pos": body_qpos,
            "joint_vel": body_qvel,
            "base_imu": imu,
            "base_angvel": angvel,
        }
        self.rate_sleep()
        return obs_dict

    def _send_actions(self):
        self.client.control_joints(control_type="position", commands=self.target_position)

    def _update_arm_actions(self, actions):
        self.target_position[18:25] = actions[:7]
        self.target_position[25:32] = actions[7:]

    def _update_waist_actions(self, actions):
        self.target_position[12:15] = actions

    def _update_head_actions(self, actions):
        self.target_position[15] = actions[0]
        self.target_position[16] = actions[1]
        self.target_position[17] = actions[2]

    def _process_pos_cmd(self, pos_cmd):
        """
        pos_cmd: a list of floats [0, 1] normalized command from external input devices
        """
        assert len(pos_cmd) == 6
        positions = [0] * 6
        for i in range(6):
            positions[i] = self.hand_lower[i] + pos_cmd[i] * (
                self.hand_upper[i] - self.hand_lower[i]
            )
            if i == 5:
                # invert thumb rotator
                positions[i] = -positions[i]
        return positions

    def _control_hand(self, actions):
        actions = self._process_pos_cmd(actions[:6]) + self._process_pos_cmd(actions[6:])
        hand_obs_dict = self.hand.send_action(actions)
        self.hand_joints = hand_obs_dict["states"]
        self.hand_touch = hand_obs_dict["hand_touch"]

    def _slow_action(self, action):
        curr_joints = self.client.joint_positions
        if len(action) == 26:
            final_joints = self.client.joint_positions.copy()
            final_joints[18:25] = action[:7]
            final_joints[25:32] = action[13:20]
        else:
            final_joints = action
        step = 60
        for i in range(step):
            time.sleep(0.05)
            target_joints = i / step * final_joints + (1 - i / step) * curr_joints
            self.client.control_joints(control_type="position", commands=target_joints)
