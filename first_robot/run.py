"""Open a MuJoCo file and press play. No GPU needed.

  uv run first_robot/run.py first_robot/1_box.xml
  uv run first_robot/run.py first_robot/2_arm.xml
  uv run first_robot/run.py first_robot/3_motor.xml --torque 2
  uv run first_robot/run.py first_robot/4_position.xml --target 0
"""

import argparse
import math
import time

import mujoco
import mujoco.viewer

parser = argparse.ArgumentParser()
parser.add_argument("file")
parser.add_argument("--torque", type=float, default=0.0, help="twist of the motor (newton metres)")
parser.add_argument("--target", type=float, default=0.0, help="4_position.xml: the angle we ask for (degrees)")
args = parser.parse_args()

model = mujoco.MjModel.from_xml_path(args.file)  # what never changes: shapes, masses, joints
data = mujoco.MjData(model)  # what changes: positions, speeds, forces
if model.nu:  # nu = number of motors
    data.qpos[0] = -1.57  # start with the arm hanging down (radians)

# a <motor> wants a torque, a <position> motor wants an angle in radians
is_position = model.nu and model.actuator_biastype[0] == mujoco.mjtBias.mjBIAS_AFFINE
command = math.radians(args.target) if is_position else args.torque

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        if model.nu:
            data.ctrl[0] = command
        mujoco.mj_step(model, data)  # move time forward by 2 milliseconds
        viewer.sync()
        time.sleep(model.opt.timestep)
