"""Does the ball fall into the cup? A mesh cup against a cup made of boxes.

  uv run first_robot/cup.py          the cup is one mesh: MuJoCo wraps it, so the hole is closed
  uv run first_robot/cup.py --boxes  the cup is 16 walls and a bottom: the hole is open
"""

import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

OUT, IN, HEIGHT, BOTTOM = 0.20, 0.17, 0.30, 0.03  # metres


def cup_mesh(n=48):
    """Points and triangles of a cup: up the outside, over the rim, down the inside."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rings = [(OUT, 0), (OUT, HEIGHT), (IN, HEIGHT), (IN, BOTTOM)]
    points = [[r * np.cos(t), r * np.sin(t), z] for r, z in rings for t in a] + [[0, 0, 0], [0, 0, BOTTOM]]
    faces = []
    for i in range(n):
        j = (i + 1) % n
        for k in range(0, 3 * n, n):
            faces += [[k + i, k + j, k + n + j], [k + i, k + n + j, k + n + i]]
        faces += [[4 * n, j, i], [4 * n + 1, 3 * n + i, 3 * n + j]]
    return np.array(points), np.array(faces)


def scene(boxes):
    spec = mujoco.MjSpec()
    world, geom = spec.worldbody, mujoco.mjtGeom
    world.add_light(pos=[0, 0, 3], dir=[0, 0, -1])
    world.add_geom(type=geom.mjGEOM_PLANE, size=[2, 2, 0.1])
    color = [0.98, 0.45, 0.2, 1]
    if boxes:
        n, r, thick = 16, (OUT + IN) / 2, (OUT - IN) / 2
        world.add_geom(type=geom.mjGEOM_CYLINDER, size=[OUT, BOTTOM / 2, 0], pos=[0, 0, BOTTOM / 2], rgba=color)
        for t in np.arange(n) * 2 * np.pi / n:
            world.add_geom(type=geom.mjGEOM_BOX, size=[thick, r * np.tan(np.pi / n) + 0.004, HEIGHT / 2],
                           pos=[r * np.cos(t), r * np.sin(t), HEIGHT / 2], quat=[np.cos(t / 2), 0, 0, np.sin(t / 2)], rgba=color)
    else:
        points, faces = cup_mesh()
        mesh = spec.add_mesh(name="cup")
        mesh.uservert, mesh.userface = points.flatten(), faces.flatten()
        world.add_geom(type=geom.mjGEOM_MESH, meshname="cup", rgba=color)
    ball = world.add_body(name="ball", pos=[0, 0, 0.7])
    ball.add_freejoint()
    ball.add_geom(type=geom.mjGEOM_SPHERE, size=[0.08, 0, 0], mass=0.3, rgba=[0.2, 0.6, 1, 1])
    return spec.compile()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--boxes", action="store_true", help="build the cup from simple shapes")
    model = scene(parser.parse_args().boxes)
    data = mujoco.MjData(model)
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(model.opt.timestep)
