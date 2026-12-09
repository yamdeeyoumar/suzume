import mujoco
import math
import time
import mujoco.viewer
from pathlib import Path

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

model = mujoco.MjModel.from_xml_path(str(model_path))
data = mujoco.MjData(model)

reset_chair()

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        if data.time >= 5.0 or has_fallen():
            reset_chair()
            print("--- New episode ---")

        mujoco.mj_step(model, data)

        viewer.sync()
        time.sleep(model.opt.timestep)
