"""Give the G1 its 29 motors inside MuJoCo, then tune them. No GPU needed.

  uv run motors/stand_mujoco.py                                      # normal motors: falls
  uv run motors/stand_mujoco.py --joints ankle --stiff 6             # only the ankles: falls backwards
  uv run motors/stand_mujoco.py --joints "ankle|knee|hip|waist" --stiff 6   # stands
"""

import argparse
import re
import time

import mujoco
import numpy as np
from stand import INERTIA, LEAN, MOTORS, g1_spec, target_pose


def load_robot(joints=".", stiff=1.0):
    spec = g1_spec()
    for joint in spec.joints[1:]:  # joint 0 is the free joint
        kp, kv, limit = next(v for k, v in MOTORS.items() if re.search(k, joint.name))
        joint.armature = INERTIA[kp]
        if re.search(joints, joint.name):
            kp, kv = kp * stiff, kv * stiff**0.5
        motor = spec.add_actuator(name=joint.name, target=joint.name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        motor.set_to_position(kp=kp, kv=kv)
        motor.forcerange = [-limit, limit]
    return spec.compile()


def simulate(joints=".", stiff=1.0, push=0.0, seconds=8.0, push_at=2.0):
    model = load_robot(joints, stiff)
    data = mujoco.MjData(model)
    target = target_pose([model.joint(i).name for i in range(1, model.njnt)])
    data.qpos[2:7] = [0.7565, np.cos(LEAN / 2), 0, -np.sin(LEAN / 2), 0]
    data.qpos[7:] = target
    data.ctrl[:] = target  # 29 target angles. MuJoCo does the rest
    poses = []
    for step in range(int(seconds / model.opt.timestep)):
        if push and step == int(push_at / model.opt.timestep):
            data.qvel[1] += push
        mujoco.mj_step(model, data)
        if step % 10 == 0:
            poses.append(data.qpos.copy())
    return model, np.array(poses), target


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--joints", default=".", help="which joints to make stiffer")
    p.add_argument("--stiff", type=float, default=1.0, help="how many times stiffer")
    p.add_argument("--push", type=float, default=0.0, help="sideways push (m/s) after 2 seconds")
    p.add_argument("--no-window", action="store_true")
    a = p.parse_args()
    model, poses, target = simulate(a.joints, a.stiff, a.push)
    down = np.flatnonzero(poses[:, 2] < 0.5)
    print("motors:", model.nu)
    print(f"fell after {down[0] * 0.02:.1f} s" if len(down) else "still standing after 8 s")
    if not a.no_window:
        import mujoco.viewer

        data = mujoco.MjData(model)
        with mujoco.viewer.launch_passive(model, data) as v:
            for q in poses:
                data.qpos[:] = q
                mujoco.mj_forward(model, data)
                v.sync()
                time.sleep(0.02)
                if not v.is_running():
                    break
