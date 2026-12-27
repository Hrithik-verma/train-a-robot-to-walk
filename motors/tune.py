"""Tune one <position> motor: change kp, kv and the limit, and read what the arm does. No window, no GPU.

  uv run motors/tune.py                        # kp 40, kv 4: good
  uv run motors/tune.py --kp 10                # weak spring: hangs low
  uv run motors/tune.py --kv 0                 # no brake: swings forever
  uv run motors/tune.py --kp 200 --kv 11 --limit 2   # too weak for the weight
  uv run motors/tune.py --kp 200 --kv 200 --limit 1e9  # too much brake: the simulation explodes
"""

import argparse
from pathlib import Path

import mujoco
import numpy as np

FILE = Path(__file__).parent.parent / "first_robot/4_position.xml"


def run(kp=40.0, kv=4.0, limit=25.0, seconds=4.0, target=0.0):
    """Start hanging down, ask for a straight arm. Returns time (s), angle (deg), torque (Nm)."""
    spec = mujoco.MjSpec.from_file(str(FILE))
    motor = spec.actuators[0]
    motor.set_to_position(kp=kp, kv=kv)
    motor.forcerange = [-limit, limit]
    model = spec.compile()
    data = mujoco.MjData(model)
    data.qpos[0] = -np.pi / 2
    data.ctrl[0] = target
    log = []
    while data.time < seconds:
        mujoco.mj_step(model, data)
        log.append((data.time, np.degrees(data.qpos[0]), data.actuator_force[0]))
        if data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number or abs(data.qvel[0]) > 1000:
            break
    return np.array(log)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--kp", type=float, default=40)
    p.add_argument("--kv", type=float, default=4)
    p.add_argument("--limit", type=float, default=25)
    a = p.parse_args()
    t, angle, torque = run(a.kp, a.kv, a.limit).T
    flips = np.mean(np.diff(np.sign(torque[-500:])) != 0)
    if t[-1] < 3.9:
        print(f"the simulation exploded after {t[-1]:.2f} s")
    elif flips > 0.5:
        print("too much brake: the torque jumps from one direction to the other in every step")
    elif np.ptp(angle[-500:]) > 2:
        print(f"never settles: still swinging {np.ptp(angle[-500:]):.0f} deg")
    else:
        moving = np.flatnonzero(abs(angle - angle[-1]) > 2)
        print(f"stops at {angle[-1]:.1f} deg (we asked for 0) after {t[moving[-1]]:.2f} s")
        print(f"overshoot {max(0, angle.max() - angle[-1]):.0f} deg, strongest torque {abs(torque).max():.0f} Nm")
