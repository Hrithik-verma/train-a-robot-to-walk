"""Hold one fixed pose with 29 motors. Does the robot stay up? No GPU needed.

  uv run motors/stand.py --stiff 0             # motors off
  uv run motors/stand.py                       # normal motors
  uv run motors/stand.py --stiff 6             # 6x stiffer
  uv run motors/stand.py --stiff 6 --push 0.6  # ... and a small push
"""

import argparse
import importlib.util
import re
import time
from pathlib import Path

import mujoco
import numpy as np

# spring (Kp), brake (Kd) and strongest torque of every motor, from mjlab's G1 model
MOTORS = {
    r"(hip_pitch|hip_yaw|waist_yaw)": (40.2, 2.56, 88),
    r"(hip_roll|knee)": (99.1, 6.31, 139),
    r"(ankle|waist_roll|waist_pitch)": (28.5, 1.81, 50),
    r"(shoulder|elbow|wrist_roll)": (14.3, 0.91, 25),
    r"(wrist_pitch|wrist_yaw)": (16.8, 1.07, 5),
}
INERTIA = {40.2: 0.0102, 99.1: 0.0251, 28.5: 0.0072, 14.3: 0.0036, 16.8: 0.0042}

# the pose we ask for (radians): knees a little bent, weight over the feet
POSE = {"hip_pitch": -0.312, "knee": 0.669, "ankle_pitch": -0.343, "shoulder_pitch": 0.2, "elbow": 0.6}
LEAN = 0.02


def g1_spec():
    """The robot file has no floor, so we add one."""
    mjlab = Path(importlib.util.find_spec("mjlab").origin).parent
    spec = mujoco.MjSpec.from_file(str(mjlab / "asset_zoo/robots/unitree_g1/xmls/g1.xml"))
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[20, 20, 0.1])
    spec.worldbody.add_light(pos=[0, 0, 5], dir=[0, 0, -1])
    return spec


def target_pose(names):
    target = np.array([next((v for k, v in POSE.items() if k in n), 0.0) for n in names])
    for i, n in enumerate(names):
        if "shoulder_roll" in n:
            target[i] = 0.2 if "left" in n else -0.2
    return target


def load_robot():
    model = g1_spec().compile()
    names = [model.joint(i).name for i in range(1, model.njnt)]
    motors = np.array([next(v for k, v in MOTORS.items() if re.search(k, n)) for n in names])
    model.dof_armature[6:] = [INERTIA[kp] for kp in motors[:, 0]]
    return model, motors, target_pose(names)


def simulate(stiff=1.0, push=0.0, seconds=8.0, push_at=2.0, watch=None):
    model, (kp, kd, limit), target = (r := load_robot())[0], r[1].T, r[2]
    kp, kd = kp * stiff, kd * min(stiff, 3)
    data = mujoco.MjData(model)
    data.qpos[2:7] = [0.7565, np.cos(LEAN / 2), 0, -np.sin(LEAN / 2), 0]
    data.qpos[7:] = target
    poses = []
    for step in range(int(seconds / model.opt.timestep)):
        angle, speed = data.qpos[7:], data.qvel[6:]
        torque = kp * (target - angle) - kd * speed  # the same line as in one_joint.py
        data.qfrc_applied[6:] = np.clip(torque, -limit, limit)
        if push and step == int(push_at / model.opt.timestep):
            data.qvel[1] += push
        mujoco.mj_step(model, data)
        if step % 10 == 0:
            poses.append(data.qpos.copy())
            if watch:
                watch(data)
    return model, np.array(poses), target


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stiff", type=float, default=1.0, help="1 = normal motors, 0 = off")
    p.add_argument("--push", type=float, default=0.0, help="sideways push (m/s) after 2 seconds")
    p.add_argument("--no-window", action="store_true")
    a = p.parse_args()

    if a.no_window:
        _, poses, target = simulate(a.stiff, a.push)
    else:
        # run once, then play it back in the viewer
        import mujoco.viewer

        model, poses, target = simulate(a.stiff, a.push)
        data = mujoco.MjData(model)
        with mujoco.viewer.launch_passive(model, data) as v:
            for q in poses:
                data.qpos[:] = q
                mujoco.mj_forward(model, data)
                v.sync()
                time.sleep(0.02)
                if not v.is_running():
                    break
    down = np.flatnonzero(poses[:, 2] < 0.5)
    print(f"fell after {down[0] * 0.02:.1f} s" if len(down) else "still standing after 8 s")
    upto = down[0] if len(down) else len(poses)
    print(f"largest joint error before that: {np.degrees(np.abs(poses[:upto, 7:] - target).max()):.0f} deg")
