"""Teach the robot to walk.

  uv run train.py                       # all rewards
  uv run train.py --rewards goal        # only the goal: watch it cheat
  uv run train.py --without jerky_moves # remove one reward and see what happens
  uv run train.py --ease-in jerky_moves # start this reward at 0 and raise it slowly
  uv run train.py --weight follow_speed=0.1   # change one weight and see what happens
  uv run train.py --robots 1024         # less GPU memory
"""

import argparse
import time
from dataclasses import asdict
from pathlib import Path

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.utils.torch import configure_torch_backends

from walk.env import ease_in, make_env_cfg, make_ppo_cfg

parser = argparse.ArgumentParser()
parser.add_argument("--rewards", default="full", choices=["goal", "full"])
parser.add_argument("--without", nargs="+", default=[], help="rewards to leave out")
parser.add_argument("--ease-in", nargs="+", default=[], help="rewards that start at 0 and grow slowly")
parser.add_argument("--weight", nargs="+", default=[], help="change a weight: name=number")
parser.add_argument("--robots", type=int, default=2048, help="robots practising at the same time")
parser.add_argument("--steps", type=int, default=2500, help="learning steps")
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--name", default=None)
args = parser.parse_args()

configure_torch_backends()
env_cfg = make_env_cfg(args.rewards, args.robots)
for name in args.without:
    del env_cfg.rewards[name]
for change in args.weight:
    name, number = change.split("=")
    env_cfg.rewards[name].weight = float(number)
for name in args.ease_in:
    ease_in(env_cfg, name, steps=1500)
ppo_cfg = make_ppo_cfg(args.steps)
env_cfg.seed = ppo_cfg.seed = args.seed

# 1. The world: thousands of robots, each with its own floor
env = ManagerBasedRlEnv(cfg=env_cfg, device="cuda:0")
env = RslRlVecEnvWrapper(env, clip_actions=ppo_cfg.clip_actions)

# 2. The learner: tries things, keeps what scored well
folder = Path("logs") / (args.name or args.rewards)
folder.mkdir(parents=True, exist_ok=True)
runner = MjlabOnPolicyRunner(env, asdict(ppo_cfg), str(folder), "cuda:0")

# 3. Practise
start = time.time()
runner.learn(args.steps, init_at_random_ep_len=True)
print(f"\nDone in {(time.time() - start) / 60:.0f} minutes. Watch it walk:")
print(f"  uv run play.py --checkpoint {folder}/model_{args.steps - 1}.pt")
