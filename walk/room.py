"""The room from the video, built in MuJoCo: a track with a line every metre, a wall and crates.

It is decoration only. Collisions are off for every piece, so the robot cannot touch it
and walks exactly as it does on the plain floor. Training does not use it.
"""

import mujoco
import numpy as np

TRACK = 30  # metres
BLUE, WHITE = (0.27, 0.56, 0.72), (0.95, 0.96, 0.97)
WALL, WALL_LOW, STRIPE = (0.80, 0.83, 0.86), (0.05, 0.22, 0.36), (1.0, 0.50, 0.13)
CRATES = [(1.0, 0.50, 0.13), (0.93, 0.72, 0.22), (0.30, 0.60, 0.92), (0.86, 0.29, 0.26)]

# Which of the 7 strokes each digit uses, like on a digital clock.
STROKES = {"0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc",
           "5": "afgcd", "6": "afgedc", "7": "abc", "8": "abcdefg", "9": "abcdfg"}  # fmt: skip
STROKE_AT = {"a": (0, 1, 1), "b": (1, 0.5, 0), "c": (1, -0.5, 0), "d": (0, -1, 1),
             "e": (-1, -0.5, 0), "f": (-1, 0.5, 0), "g": (0, 0, 1)}  # fmt: skip


def add_room(spec):
    """Add the room to a MuJoCo scene before it is built."""

    def box(pos, size, color):
        spec.worldbody.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=pos,
            size=[s / 2 for s in size],
            rgba=[*color, 1],
            contype=0,  # these two zeros mean "touches nothing"
            conaffinity=0,
        )

    # The track, a line every metre, and its number.
    middle = TRACK / 2 - 1
    box((middle, 0, 0.001), (TRACK + 2, 4.4, 0.002), BLUE)
    for side in (-1, 1):
        box((middle, side * 2.22, 0.002), (TRACK + 2, 0.05, 0.004), WHITE)
    for metre in range(TRACK):
        box((metre, 0, 0.002), (0.04, 4.4, 0.004), WHITE)
        for i, digit in enumerate(str(metre)):
            for stroke in STROKES[digit]:
                x, y, flat = STROKE_AT[stroke]
                pos = (metre + 0.2 + 0.2 * i + 0.06 * x, -1.0 + 0.11 * y, 0.002)
                box(pos, (0.14, 0.025, 0.004) if flat else (0.025, 0.12, 0.004), WHITE)

    # The wall: light on top, dark below, with an orange stripe.
    box((middle, 4.6, 1.6), (TRACK + 14, 0.12, 3.2), WALL)
    box((middle, 4.52, 0.55), (TRACK + 14, 0.04, 1.1), WALL_LOW)
    box((middle, 4.49, 1.12), (TRACK + 14, 0.05, 0.05), STRIPE)

    # Crates along the wall, so you can see how fast the robot moves.
    rng = np.random.default_rng(3)
    for k in range(-3, 18):
        s = float(rng.uniform(0.45, 0.8))
        box((k * 1.9, 3.75, s / 2), (s, s, s), CRATES[k % 4])
        if k % 3 == 0:
            box((k * 1.9 + 0.05, 3.75, s + 0.2), (0.4, 0.4, 0.4), CRATES[(k + 1) % 4])

    # A sun that follows the robot, so its shadow never runs out. Then sky and soft light.
    spec.body("robot/pelvis").add_light(
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        mode=mujoco.mjtCamLight.mjCAMLIGHT_TRACK,
        pos=(-0.8, -1.6, 3.0),
        dir=(0.25, 0.5, -0.95),
        diffuse=(0.55, 0.55, 0.55),
        specular=(0.2, 0.2, 0.2),
        castshadow=True,
    )
    spec.add_texture(
        name="sky",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=(0.62, 0.70, 0.80),
        rgb2=(0.42, 0.48, 0.56),
        width=256,
        height=1536,
    )
    spec.visual.headlight.ambient = (0.50, 0.50, 0.50)
    spec.visual.headlight.diffuse = (0.25, 0.25, 0.25)


def use_room(cfg, speed):
    """Put the room in the world, start on the 0 m line, and start again at the end of the track."""
    cfg.scene.spec_fn = add_room
    cfg.scene.terrain.lights = ()  # the room brings its own sun
    cfg.commands["twist"].debug_vis = False  # hide the arrow over the head

    floor = cfg.scene.terrain.textures[0]
    floor.rgb1, floor.rgb2, floor.markrgb = (0.50, 0.54, 0.60), (0.50, 0.54, 0.60), (0.36, 0.40, 0.46)
    cfg.scene.terrain.materials[0].reflectance = 0.05

    start = cfg.events["reset_base"].params["pose_range"]
    start["x"] = start["y"] = start["yaw"] = (0.0, 0.0)
    cfg.episode_length_s = (TRACK - 3) / max(abs(speed), 0.1)

    # The same side view as the video.
    cfg.viewer.distance, cfg.viewer.azimuth, cfg.viewer.elevation = 3.4, 115.0, -8.0
    return cfg


def stay_on_track(env, policy):
    """Steer like a driver: the further from the middle line, the more we ask the robot to turn back.

    The trained robot drifts about 20 cm sideways per metre. Without this it walks into the wall.
    """
    env = env.unwrapped
    robot, twist = env.scene["robot"], env.command_manager.get_term("twist")

    def steer(obs):
        off_middle = robot.data.root_link_pos_w[:, 1] - env.scene.env_origins[:, 1]
        twist.heading_target[:] = (-1.0 * off_middle).clamp(-0.5, 0.5)
        return policy(obs)

    return steer
