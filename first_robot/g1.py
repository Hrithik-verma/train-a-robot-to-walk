"""Load a real humanoid, the Unitree G1, and press play. It drops: its file has joints, but no motors.

  uv run first_robot/g1.py
"""

import importlib.util
import time
from pathlib import Path

import mujoco
import mujoco.viewer

mjlab = Path(importlib.util.find_spec("mjlab").origin).parent
file = mjlab / "asset_zoo/robots/unitree_g1/xmls/g1.xml"

spec = mujoco.MjSpec.from_file(str(file))  # the robot file has no floor, so we add one
spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1])
spec.worldbody.add_light(pos=[0, -2, 3], dir=[0, 1, -1])
model = spec.compile()
data = mujoco.MjData(model)
data.qpos[2] = 0.79  # start with the feet on the floor

print("lines in the file:", len(file.read_text().splitlines()))
print("bodies:", model.nbody - 1, " joints:", model.njnt, " motors:", model.nu)

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(model.opt.timestep)
