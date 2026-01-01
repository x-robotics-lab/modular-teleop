"""
Usage: python tools/run_sim_teleop_gr1.py
"""
import sys
sys.path.insert(0, './')
import mujoco
import time
import mujoco_viewer
from agents.quest_agent import DualArmQuestAgent

import numpy as np


model = mujoco.MjModel.from_xml_path('assets/gr1/gr1t2.xml')
model.opt.gravity[:] = 0.0  # Set gravity to zero in all three axes
data = mujoco.MjData(model)


# create the viewer object
viewer = mujoco_viewer.MujocoViewer(model, data)
agent = DualArmQuestAgent(robot_type='GR1')

ts = np.concatenate([
    np.linspace(-np.pi, np.pi, 201),
    np.linspace(-np.pi, np.pi, 201),
    np.linspace(-np.pi, np.pi, 201),
    np.linspace(-np.pi, np.pi, 201),
])

# simulate and render
trajs = []
for i in range(2000):
    # print(_)
    time.sleep(0.05)
    if viewer.is_alive:
        obs = {
            'qpos': data.qpos,
        }
        trajs.append(data.qpos.copy())
        arm_hand_actions, head_action, waist_actions = agent.act(obs)

        data.qpos[18:25] = arm_hand_actions[:7]
        data.qpos[25:32] = arm_hand_actions[13:20]
        data.qpos[12:15] = waist_actions
        data.qpos[15:18] = head_action
        mujoco.mj_step(model, data)
        viewer.render()
    else:
        break
trajs = np.stack(trajs)
viewer.close()
# np.save('traj.npy', trajs)
exit()
