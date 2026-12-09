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
servo_id = model.actuator("bracket1_servo").id

mujoco.mj_forward(model, data)
seat_id = model.body("seat").id
print("Robot COM:", data.subtree_com[seat_id])

next_print = 0.0

seat_id = model.body("seat").id

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():

        data.xfrc_applied[seat_id, 0] = (
    0.02 if 3.0 <= data.time < 3.1 else 0.0
)
        
        mujoco.mj_step(model, data)

        if data.time >= next_print:
            mujoco.mj_forward(model, data)

            rotation = data.body("seat").xmat.reshape(3, 3)
            seat_up = rotation[:, 2]

            print(
                f"t={data.time:.1f}s  "
                f"lean X={seat_up[0]:+.5f}  "
                f"lean Y={seat_up[1]:+.5f}"
            )

            next_print = data.time + 0.02

        viewer.sync()
        time.sleep(model.opt.timestep)
