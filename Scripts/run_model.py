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

model = mujoco.MjModel.from_xml_path(str(model_path))
data = mujoco.MjData(model)

data.ctrl[:] = 0
mujoco.mj_forward(model, data)
seat_id = model.body("seat").id
print("Robot COM:", data.subtree_com[seat_id])

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(model.opt.timestep)

mujoco.mj_forward(model, data)

seat_rotation = data.body("seat").xmat.reshape(3, 3)
cos_tilt = seat_rotation[2, 2]

tilt = math.acos(max(-1.0, min(1.0, cos_tilt)))
print("Seat tilt:", math.degrees(tilt), "degrees")

seat_up = seat_rotation[:, 2]
print("Seat Z axis in world coordinates:", seat_up)
