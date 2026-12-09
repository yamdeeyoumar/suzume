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

model = mujoco.MjModel.from_xml_path(str(model_path))
data = mujoco.MjData(model)

reset_chair()

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        viewer.sync()
        time.sleep(model.opt.timestep)
