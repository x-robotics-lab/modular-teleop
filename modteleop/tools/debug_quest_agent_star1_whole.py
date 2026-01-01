import mujoco
import mujoco_viewer
import numpy as np

from tqdm import tqdm
from locomotion.star1 import LocomotionAgent
from scipy.spatial.transform import Rotation as R
from agents.quest_agent import DualArmQuestAgent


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


def get_obs(data, cfg):
    """Extracts an observation from the mujoco data structure
    """
    q = np.zeros((cfg.env.num_joints), dtype=np.double)
    dq = np.zeros((cfg.env.num_joints), dtype=np.double)
    for i in range(cfg.env.num_joints):
        q[i] = data.sensor('{}_p'.format(cfg.robot_config.joint_names[i])).data.astype(float)
        dq[i] = data.sensor('{}_v'.format(cfg.robot_config.joint_names[i])).data.astype(float)
    quat = data.sensor('orientation').data[[1, 2, 3, 0]].astype(np.double)
    r = R.from_quat(quat)
    v = r.apply(data.qvel[:3], inverse=True).astype(np.double)  # In the base frame
    omega = data.sensor('angular-velocity').data.astype(np.double)
    gvec = r.apply(np.array([0., 0., -1.]), inverse=True).astype(np.double)
    return (q, dq, quat, v, omega, gvec)


def pd_control(target_q, q, kp, target_dq, dq, kd):
    """Calculates torques from position commands
    """
    return (target_q - q) * kp + (target_dq - dq) * kd


def run_mujoco(cfg):
    """
    Run the Mujoco simulation using the provided policy and configuration.

    Args:
        policy: The policy used for controlling the simulation.
        cfg: The configuration object containing simulation settings.

    Returns:
        None
    """
    model = mujoco.MjModel.from_xml_path(cfg.sim_config.mujoco_model_path)
    # model.opt.gravity[:] = 0.0  # Set gravity to zero in all three axes
    model.opt.timestep = cfg.sim_config.dt
    data = mujoco.MjData(model)

    init_qpos = np.array([
        0, 0, 0,         # base slide x, y, z
        1, 0, 0, 0,        # base ball quaternion w, x, y, z
        0, 0,
        0, 0, 0, -0.5, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, -0.5, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0,
        0, 0, 0.2, -0.4, 0.2, 0,   # left leg joints
        0, 0, 0.2, -0.4, 0.2, 0    # right leg joints
    ])
    data.qpos[:] = init_qpos  # apply it

    # Advance the simulation to reflect the new state (optional)
    mujoco.mj_forward(model, data)
    viewer = mujoco_viewer.MujocoViewer(model, data)

    target_q = np.zeros(cfg.env.num_joints, dtype=np.double)
    count_lowlevel = 0

    agent = DualArmQuestAgent(robot_type="STAR1")

    locomotion_policy = LocomotionAgent()

    for _ in tqdm(range(int(cfg.sim_config.sim_duration / cfg.sim_config.dt)), desc="Simulating..."):

        # Obtain an observation
        q, dq, quat, v, omega, gvec = get_obs(data, cfg)

        # 1000hz -> 100hz
        if count_lowlevel % cfg.sim_config.decimation == 0:
            obs_dict = {
                'q': q,
                'dq': dq,
                'quat': quat,
                'phase_count': count_lowlevel,
                'cmd': cmd,
                'omega': omega,
            }
            target_ = locomotion_policy.act(obs_dict)
            target_q[-cfg.env.num_actions-24:-24] = target_

        target_dq = np.zeros(cfg.env.num_joints, dtype=np.double)
        # Generate PD control
        # print(data.qpos[:7])
        obs = {
            'qpos': data.qpos,
        }
        arm_hand_actions, head_action, waist_actions, forward = agent.act(obs)
        target_q[:7] = arm_hand_actions[:7]
        target_q[9:16] = arm_hand_actions[13:20]
        cmd.vx = forward[0]
        cmd.dyaw = forward[1]
        if abs(cmd.vx) + abs(cmd.dyaw) > 0.1:
            cmd.move = 0
        else:
            cmd.move = 1
        # print(forward)
        tau = pd_control(target_q, q, cfg.robot_config.kps,
                         target_dq, dq, cfg.robot_config.kds)  # Calc torques
        tau = np.clip(tau, -cfg.robot_config.tau_limit, cfg.robot_config.tau_limit)  # Clamp torques
        data.ctrl = tau
        mujoco.mj_step(model, data)
        viewer.render()
        count_lowlevel += 1

    viewer.close()


if __name__ == '__main__':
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

    run_mujoco(Cfg())
