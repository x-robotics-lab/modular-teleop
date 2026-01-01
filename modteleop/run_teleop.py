import os
import cv2
import time
import tyro
import pickle
import numpy as np

from glob import glob
from pynput import keyboard
from termcolor import cprint
from datetime import datetime
from dataclasses import dataclass

from envs.gr1 import GR1
from envs.camera import Camera
from agents.quest_agent import DualArmQuestAgent
from utils.utils import MovingAverageQueue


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
    # Wait for new observation data
    fn = obs_dict['t_name']
    fn = os.path.join(cache_name, fn)
    vis_image = np.concatenate([
        obs_dict["head_image"], obs_dict["right_wrist_image"], obs_dict["left_wrist_image"],
    ], axis=1)
    cv2.imwrite(str(fn + ".jpg"), vis_image)
    with open(fn + ".pkl", "wb") as f:
        pickle.dump(obs_dict, f)
    print(f"Saving {fn}")


def main(config):
    task_name = 'data/250815_dishwasher_nowaist'
    num_trajs = (
        len(glob(task_name + '/25*/')) +
        len(glob(task_name + '/train/25*/')) +
        len(glob(task_name + '/test/25*'))
    )
    print(f"Collected Trajs: {num_trajs}")
    camera_client = Camera()
    agent = DualArmQuestAgent(
        robot_type="GR1"
    )  # teleop interface
    # data saving camera client
    env = GR1(
        rate=100,
        gripper_type="ability_hand",
    )
    obs_dict = env.reset()
    obs = obs_dict["joint_pos"]
    cache_name = os.path.join(
        task_name,
        datetime.now().strftime("%y%m%d_%H%M%S")
    )

    # debugging camera code
    # while True:
    #     camera_client.get_image()
    #     head_image, head_depth, rw_image, rw_depth, lw_image, lw_depth = camera_client.get_image()
    #     image = np.concatenate([head_image, rw_image, lw_image], axis=0)
    #     cv2.imshow('debug', image)
    #     cv2.waitKey(1)
    #     time.sleep(0.02)

    obs_dict_list = []

    cprint("Start Building the Environment", "green", attrs=["bold"])

    _step_t = time.time()
    _control_t = time.time()

    hz = 20
    last_send_time = time.time()
    trigger_save_data = False
    arm_hand_actions, head_actions, waist_actions = None, None, None
    i = 0

    action_queue = MovingAverageQueue(20, 26, 0.7)
    last_arm_hand_actions = None

    while True:
        if trigger_state["r"]:
            trigger_save_data = True

        mjc_obs = obs.copy()
        mjc_obs[:12] = 0
        mjc_obs_dict = {
            "qpos": mjc_obs,
            "imu": obs_dict["base_imu"]
        }
        agent.act(mjc_obs_dict)
        # robot execution

        current_time = time.time()
        if i == 0 or (current_time - last_send_time >= 1 / hz):
            mjc_obs = obs.copy()
            mjc_obs[:12] = 0
            mjc_obs_dict = {
                "qpos": mjc_obs,
                "imu": obs_dict["base_imu"]
            }
            # read quest and output actions
            arm_hand_actions, head_actions, waist_actions = agent.act(mjc_obs_dict)

            if i == 0:
                last_arm_hand_actions = arm_hand_actions.copy()
                for k in range(20):
                    action_queue.add(arm_hand_actions)
            copied_action = arm_hand_actions.copy()
            arm_hand_actions = action_queue.add(arm_hand_actions)
            arm_hand_actions[7:13] = copied_action[7:13]
            arm_hand_actions[20:] = copied_action[20:]

            if not config.control_head:
                head_actions = np.array([0.6, 0.0, 0.0])

            if config.save_data and trigger_save_data:
                head_image, head_depth, rw_image, rw_depth, lw_image, lw_depth = camera_client.get_image()
                timestamp_name = datetime.now().isoformat().replace(":", "-").replace(".", "-")
                obs_dict_list.append({
                    "states": obs,
                    "joint_vel": obs_dict["joint_vel"],
                    "base_imu": obs_dict["base_imu"],
                    "base_angvel": obs_dict["base_angvel"],
                    "actions": arm_hand_actions,
                    "head_actions": head_actions,
                    "waist_actions": waist_actions,
                    "last_actions": last_arm_hand_actions,
                    "hand_states": np.array(env.hand_joints),
                    "hand_touch": np.array(env.hand_touch),
                    "timestamp": time.time(),
                    "t_name": timestamp_name,
                    "head_image": head_image,
                    "head_depth": head_depth,
                    "right_wrist_image": rw_image,
                    "right_wrist_depth": rw_depth,
                    "left_wrist_image": lw_image,
                    "left_wrist_depth": lw_depth,
                })
            last_arm_hand_actions = arm_hand_actions.copy()
            last_send_time = time.time()

        # control robot
        obs_dict = env.step(arm_hand_actions, head_actions, waist_actions)
        obs = obs_dict["joint_pos"]

        i += 1
        print(f'{len(obs_dict_list)} | control frequency: {1 / (time.time() - _step_t):.2f} Hz')
        _step_t = time.time()

        if trigger_state["l"]:
            for i, obs_dict in enumerate(obs_dict_list):
                print(f"{i} / {len(obs_dict_list)}")
                save(cache_name, obs_dict)
            trigger_save_data = False
            time.sleep(1.0)

        if trigger_state["l"] and not trigger_save_data:
            break


@dataclass
class Config:
    save_data: bool = False
    control_head: bool = False


if __name__ == "__main__":
    main(tyro.cli(Config))
