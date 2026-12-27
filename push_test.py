"""How hard can you push it? 64 robots walk, each one gets a harder sideways push.

  uv run push_test.py
"""

import argparse

import torch

from walk.env import always_walk, load_policy, make_env_cfg

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", default="checkpoints/walk.pt")
parser.add_argument("--robots", type=int, default=64)
parser.add_argument("--hardest", type=float, default=4.0, help="hardest push (m/s of sideways speed)")
args = parser.parse_args()

cfg = always_walk(make_env_cfg(num_robots=args.robots, play=True), speed=0.6)
cfg.terminations.pop("fell_over")  # let fallen robots stay down, so we can count them
env, policy = load_policy(args.checkpoint, cfg)
robots = env.unwrapped.sim.data

push = torch.linspace(0, args.hardest, args.robots, device=env.device)
fell = torch.zeros(args.robots, dtype=torch.bool, device=env.device)
obs = env.get_observations()
with torch.inference_mode():
    for step in range(300):  # 6 seconds
        if step == 100:
            robots.qvel[:, 1] += push  # the push, 2 seconds in
        obs, *_ = env.step(policy(obs))
        fell |= robots.qpos[:, 2] < 0.45  # hips lower than 45 cm = it fell

for p, f in zip(push.tolist(), fell.tolist()):
    print(f"{p:4.2f} m/s  {'FELL' if f else 'ok'}")
print(f"\n{args.robots - int(fell.sum())} of {args.robots} stayed on their feet")
env.close()
