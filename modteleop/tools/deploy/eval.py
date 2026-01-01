"""
Evaluate on dataset, no hardware deployment
"""
import time
import tyro
import torch
from torch.nn.functional import mse_loss
import numpy as np
from glob import glob
from dataclasses import dataclass
from agents.diffusion.diffusion_agent_sync import DiffusionAgent
from minbc.dataset.data_processing import iterate


@dataclass
class EvalConfig:
    ckpt_path: str = "outputs/test/seed0_1116_140655_2yW4/model_epoch_300.ckpt"
    data_dir: str = "data/init/test/"
    num_diffusion_iters: int = 5


def main(config):
    dp_agent = DiffusionAgent(ckpt_path=config.ckpt_path)

    test_trajs = glob(config.data_dir + '*/')
    controls = []
    pred_actions = []
    delta_action = []
    for data_dir in test_trajs:
        data = iterate(data_dir, dp_agent.config)

        last_action = data[0]["actions"]

        start = time.time()
        max_infer_time = 0
        for i, obs in enumerate(data):
            control = obs["actions"]
            delta_action.append(control - last_action)
            last_action = control
            controls.append(control)
            infer_start = time.time()
            pred_actions.append(dp_agent.act(obs)[:-3])
            infer_time = time.time() - infer_start
            max_infer_time = max(max_infer_time, infer_time)
            print(mse_loss(torch.from_numpy(np.array(pred_actions)),
                           torch.from_numpy(np.array(controls)), reduction='none').mean().item())

        print(f"time: {time.time() - start:.2f} | "
              f"Hz: {len(data) / (time.time() - start):.2f} | "
              f"Max Inference Time: {max_infer_time:.2f}")

    pred_actions = torch.from_numpy(np.array(pred_actions))
    # controls are before normalization
    controls = torch.from_numpy(np.array(controls))

    mse = mse_loss(pred_actions, controls, reduction='none').mean().item()
    print(mse)


if __name__ == "__main__":
    main(tyro.cli(EvalConfig))
