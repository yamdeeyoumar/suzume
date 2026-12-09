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

reset_chair()

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        truncated = data.time >= 5.0
        terminated = has_fallen()
        if truncated or terminated:
            print("Terminated:", terminated, "Truncated:", truncated)
            observation = get_observation()
            print("World Up in IMU frame:", observation[:3])
            print("Gyro", observation[3:])
            reset_chair()
            print("--- New episode ---")
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(model.opt.timestep)
