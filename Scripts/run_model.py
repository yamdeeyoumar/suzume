import mujoco
import math
import time
import mujoco.viewer
from pathlib import Path
import numpy as np

model_path = (
    Path(__file__).resolve().parent.parent
    / "model"
    / "chair.xml"
)

def reset_chair():
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)

def has_fallen():
    mujoco.mj_forward(model, data)
    rotation = data.body("seat").xmat.reshape(3, 3)
    return rotation[2, 2] < math.cos(math.radians(44))

def get_observation():
    mujoco.mj_forward(model, data)
    rotation = data.site("imu").xmat.reshape(3, 3)
    gyro = data.sensor("seat_gyro").data.copy()
    return np.concatenate((rotation[2, :].copy(), gyro))

model = mujoco.MjModel.from_xml_path(str(model_path))
data = mujoco.MjData(model)

actuator_names = [
    "bracket1_servo",
    "leg1_servo",
    "bracket2_servo",
    "leg2_servo",
    "bracket3_servo",
    "leg3_servo",
]

actuator_ids = []

for name in actuator_names:
    actuator_ids.append(model.actuator(name).id)

def apply_action(action):
    action = np.clip(action, -1, 1)
    action = 0.1 * action
    for i, actuator_id in enumerate(actuator_ids):
        data.ctrl[actuator_id] = action[i]

def step_action(action):
    apply_action(action)
    for _ in range(20):
        mujoco.mj_step(model, data)
    observation = get_observation()
    reward = get_reward(observation)
    truncated = data.time >= 5.0
    terminated = has_fallen()
    info = {}
    return observation, reward, terminated, truncated, info

def get_reward(observation):
    return float(observation[2])

reset_chair()

action = np.zeros(6)
episode_return = 0.0

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        observation, reward, terminated, truncated, info = step_action(action)
        episode_return += reward
        if truncated or terminated:
            print("Terminated:", terminated, "Truncated:", truncated)
            print("World Up in IMU frame:", observation[:3])
            print("Gyro", observation[3:])
            print("Reward:", reward)
            print("Episode Return:", episode_return)
            reset_chair()
            episode_return = 0.0
            print("--- New episode ---")
            print(actuator_ids)
        viewer.sync()
        time.sleep(0.02)
