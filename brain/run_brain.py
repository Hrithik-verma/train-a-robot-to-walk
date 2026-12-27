"""The robot's brain in plain NumPy: 99 numbers in, 29 numbers out, 50 times a second. No GPU needed.

  uv run brain/run_brain.py                  # walk at 0.8 m/s
  uv run brain/run_brain.py --speed 0        # stand
  uv run brain/run_brain.py --hide tilt      # hide one input from the brain and see what happens
"""

import argparse
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "motors"))
from stand_mujoco import load_robot as add_motors  # noqa: E402  (lesson 4: the G1 with its 29 motors)

# What each of the 99 inputs means
INPUTS = {
    "speed": slice(0, 3),  # how fast the body moves (m/s): forward, left, up
    "spin": slice(3, 6),  # how fast the body turns (rad/s)
    "tilt": slice(6, 9),  # which way is down, seen from the robot. (0, 0, -1) = upright
    "angles": slice(9, 38),  # 29 joint angles, measured from the standing pose
    "joint_speeds": slice(38, 67),  # 29 joint speeds
    "last": slice(67, 96),  # the 29 numbers the brain gave last time
    "command": slice(96, 99),  # what we ask for: forward, sideways, turn
}

STANDING = {"hip_pitch": -0.312, "knee": 0.669, "ankle_pitch": -0.363, "shoulder_pitch": 0.2, "elbow": 0.6,
            "left_shoulder_roll": 0.2, "right_shoulder_roll": -0.2}  # fmt: skip


class Brain:
    """Four layers. Each one: multiply by weights, add a bias, bend the result."""

    def __init__(self, file=HERE / "checkpoints/brain.npz"):
        b = np.load(file)
        self.mean, self.std = b["mean"], b["std"]
        self.layers = [(b[f"w{i}"], b[f"b{i}"]) for i in range(4)]

    def think(self, x):
        x = (x - self.mean) / (self.std + 0.01)  # make all inputs about the same size
        for i, (weights, bias) in enumerate(self.layers):
            x = weights @ x + bias
            if i < 3:
                x = np.where(x > 0, x, np.exp(np.minimum(x, 0)) - 1)  # ELU: keep plus, squash minus
        return x


def build():
    """The G1 with motors, and the same physics settings as in training."""
    model = add_motors()
    model.opt.timestep = 0.005
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    model.opt.iterations, model.opt.ls_iterations = 10, 20
    for g in range(model.ngeom):
        name = model.geom(g).name
        if "foot" in name:
            model.geom_priority[g], model.geom_condim[g], model.geom_friction[g, 0] = 1, 3, 0.6
        elif "collision" in name:
            model.geom_condim[g] = 1
    names = [model.joint(i).name for i in range(1, model.njnt)]
    standing = np.array([next((v for k, v in STANDING.items() if k in n), 0.0) for n in names])
    # one step of the output moves a joint by a quarter of what its motor can hold
    scale = 0.25 * model.actuator_forcerange[:, 1] / model.actuator_gainprm[:, 0]
    return model, standing, scale


def look(model, data, standing, last, command):
    """Collect the 99 numbers."""
    down = data.body("pelvis").xmat.reshape(3, 3).T @ np.array([0, 0, -1.0])
    return np.concatenate([
        data.sensor("imu_lin_vel").data,
        data.sensor("imu_ang_vel").data,
        down,
        data.qpos[7:] - standing,
        data.qvel[6:],
        last,
        command,
    ])  # fmt: skip


def walk(command=(0.8, 0.0, 0.0), seconds=10.0, hide=None, hide_at=0.0, trick=None, brain=None, stop=True):
    """trick(tick, x) may change the 99 numbers before the brain sees them."""
    model, standing, scale = build()
    data, brain, last = mujoco.MjData(model), brain or Brain(), np.zeros(29)
    data.qpos[2], data.qpos[7:] = 0.76, standing
    history = []
    for tick in range(int(seconds * 50)):
        mujoco.mj_forward(model, data)
        x = look(model, data, standing, last, np.array(command))
        if hide and tick >= hide_at * 50:
            x[INPUTS[hide]] = brain.mean[INPUTS[hide]]  # the brain only sees the average
        if trick:
            trick(tick, x)
        last = brain.think(x)
        data.ctrl[:] = standing + scale * last  # 29 target angles
        for _ in range(4):  # 4 physics steps of 5 ms = 20 ms, so 50 times a second
            mujoco.mj_step(model, data)
        history.append((data.qpos.copy(), x, last))
        if stop and data.qpos[2] < 0.35:
            break
    return model, history


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--speed", type=float, default=0.8, help="forward (m/s)")
    p.add_argument("--turn", type=float, default=0.0, help="turn (rad/s)")
    p.add_argument("--hide", choices=INPUTS, default=None, help="hide this input from the brain")
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--no-window", action="store_true")
    a = p.parse_args()
    model, history = walk((a.speed, 0, a.turn), a.seconds, a.hide)
    x, y = history[-1][0][:2]
    t = len(history) / 50
    print(f"{'fell' if t < a.seconds else 'still up'} after {t:.1f} s, {np.hypot(x, y):.1f} m from the start")
    if not a.no_window:
        import mujoco.viewer

        data = mujoco.MjData(model)
        with mujoco.viewer.launch_passive(model, data) as v:
            for q, _, _ in history:
                data.qpos[:] = q
                mujoco.mj_forward(model, data)
                v.sync()
                time.sleep(0.02)
                if not v.is_running():
                    break
