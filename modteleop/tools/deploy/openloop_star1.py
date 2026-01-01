import time
from dataclasses import dataclass
from glob import glob
import tyro
import numpy as np
from agents.diffusion.diffusion_agent_sync import DiffusionAgent
from agents.diffusion.diffusion_agent_client import DiffusionAgentClient
from minbc.dataset.data_processing import iterate


@dataclass
class EvalConfig:
    ckpt_path: str
    data_dir: str
    use_async: bool = False
    hardware_eval: bool = False


def main(config):
    frequency = 20  # Target frequency in Hz
    interval = 1 / frequency  # Time per cycle in seconds

    if config.hardware_eval:
        from envs.gr1 import GR1
        env = GR1(
            rate=100,
            gripper_type="ability_hand",
        )

    if config.use_async:
        dp_agent = DiffusionAgentClient(ckpt_path=config.ckpt_path, temporal_ensemble_mode="act")
    else:
        dp_agent = DiffusionAgent(ckpt_path=config.ckpt_path)

    test_trajs = sorted(glob(config.data_dir + '*/'))

    all_hand_error = 0
    all_arm_error = 0
    cnt = 0
    for data_dir in test_trajs:
        data = iterate(data_dir, dp_agent.config)
        for i, obs in enumerate(data):
            # supposed to be 10Hz
            # if config.use_async:
            #     dp_agent.compile_inference(
            #         obs, num_diffusion_iters=30
            #     )
            obs['head_depth'] = obs['head_depth'][None]
            start_time = time.time()
            action = dp_agent.act(obs)
            pred_hand_arm_action = action[:26]
            gt_hand_arm_action = obs["actions"]

            pred_head_action = action[26:28]
            gt_head_action = obs["head_actions"]

            pred_cmd = action[28:]
            gt_cmd = obs['cmd']

            hand_arm_error = ((pred_hand_arm_action - gt_hand_arm_action) ** 2).mean()
            head_error = ((pred_head_action - gt_head_action) ** 2).mean()
            cmd_error = ((pred_cmd - gt_cmd) ** 2).mean()

            print(f'{hand_arm_error:.4f} | {head_error:.4f} | {cmd_error:.4f}')

            if config.hardware_eval:
                while True:
                    env.step(action, head_actions, waist_actions)
                    elapsed_time = time.time() - start_time
                    if elapsed_time > interval:
                        break

        exit()


if __name__ == "__main__":
    # python tools/deploy/openloop.py \
    # --data-dir data/250725_dishwasher_nowaist_nohandeye/ \
    # --ckpt-path outputs/250725_dishwasher_nowaist_nohandeye/250801_dp/model_last.ckpt
    main(tyro.cli(EvalConfig))
