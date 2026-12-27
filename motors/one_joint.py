"""One motor, one arm, 1 kg in the hand. No GPU needed.

  uv run motors/one_joint.py                   # good settings
  uv run motors/one_joint.py --kd 0            # no brake: it keeps swinging
  uv run motors/one_joint.py --kp 10 --kd 2    # weak spring: it hangs low
"""

import argparse

import mujoco
import numpy as np

ARM = """
<mujoco>
  <option timestep="0.001"/>
  <worldbody>
    <light pos="0 -2 2" dir="0 1 -1"/>
    <body pos="0 0 1">
      <joint name="elbow" axis="0 -1 0" armature="0.004"/>
      <geom type="capsule" fromto="0 0 0 0.4 0 0" size="0.03" mass="0.001"/>
      <geom type="sphere" pos="0.4 0 0" size="0.06" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""


def motor(target, angle, speed, kp, kd, limit=25.0):
    """The whole idea of PD control, in one line."""
    torque = kp * (target - angle) - kd * speed
    return np.clip(torque, -limit, limit)  # a real motor has a maximum


def run(kp, kd, seconds=4.0, start=-1.5, target=0.0, loop_hz=1000):
    """Start hanging down, ask for a straight arm. Returns time, angle, torque."""
    model = mujoco.MjModel.from_xml_string(ARM)
    data = mujoco.MjData(model)
    data.qpos[0] = start
    every = round(1000 / loop_hz)  # how often the motor board looks at the angle
    log = []
    for step in range(int(seconds * 1000)):
        if step % every == 0:
            data.qfrc_applied[0] = motor(target, data.qpos[0], data.qvel[0], kp, kd)
        mujoco.mj_step(model, data)
        log.append((data.time, data.qpos[0], data.qfrc_applied[0]))
        if abs(data.qvel[0]) > 1000:
            break
    return np.array(log)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--kp", type=float, default=40)
    p.add_argument("--kd", type=float, default=4)
    p.add_argument("--loop-hz", type=int, default=1000, help="motor updates per second")
    a = p.parse_args()
    log = run(a.kp, a.kd, loop_hz=a.loop_hz)
    for t in (0.1, 0.2, 0.5, 1, 2, 3.9):
        row = log[min(int(t * 1000), len(log) - 1)]
        print(f"{row[0]:4.1f} s   angle {np.degrees(row[1]):7.1f} deg   torque {row[2]:6.1f} Nm")
    last = np.degrees(log[-1000:, 1])
    print(f"\nlast second: {last.mean():.1f} deg, still moving {np.ptp(last):.1f} deg (we asked for 0)")
