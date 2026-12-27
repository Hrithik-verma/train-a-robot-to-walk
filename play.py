"""Watch a trained robot.

  uv run play.py                                  # the robot that comes with this project
  uv run play.py --checkpoint logs/goal/model_999.pt
  uv run play.py --plain                          # empty floor, no room
  uv run play.py --video walk.mp4                 # no window, save a video instead
"""

import argparse
import os

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", default="checkpoints/walk.pt")
parser.add_argument("--speed", type=float, default=0.8, help="how fast to walk (m/s)")
parser.add_argument("--robots", type=int, default=1)
parser.add_argument("--plain", action="store_true", help="empty floor instead of the room")
parser.add_argument("--video", default=None, help="save an mp4 instead of opening a window")
parser.add_argument("--seconds", type=float, default=8.0, help="video length")
args = parser.parse_args()
if args.video:
    os.environ.setdefault("MUJOCO_GL", "egl")

import torch  # noqa: E402

from walk.env import always_walk, load_policy, make_env_cfg  # noqa: E402
from walk.room import stay_on_track, use_room  # noqa: E402

cfg = always_walk(make_env_cfg(num_robots=args.robots, play=True), args.speed)
room = not args.plain and args.robots <= 4 and args.speed > 0  # the track fits four robots
if room:
    cfg = use_room(cfg, args.speed)
cfg.viewer.width, cfg.viewer.height = 1280, 720
env, policy = load_policy(args.checkpoint, cfg, render_mode="rgb_array" if args.video else None)
if room:
    policy = stay_on_track(env, policy)

if args.video:
    import mediapy

    frames, obs = [], env.get_observations()
    with torch.inference_mode():
        for _ in range(int(args.seconds / env.unwrapped.step_dt)):
            obs, *_ = env.step(policy(obs))
            frames.append(env.unwrapped.render())
    mediapy.write_video(args.video, frames, fps=round(1 / env.unwrapped.step_dt))
    print("saved", args.video)
else:
    from mjlab.viewer import NativeMujocoViewer

    NativeMujocoViewer(env, policy).run()
env.close()
