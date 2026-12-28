"""Teach the robot to walk with our own PPO (ppo/ppo.py). No learning library.

  uv run ppo/train.py
  uv run ppo/train.py --no-brakes          # remove the two things that keep steps small
  uv run play.py --checkpoint logs/my_ppo/model_2499.pt
"""

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.torch import configure_torch_backends
from torch.utils.tensorboard import SummaryWriter

import ppo
from ppo import GAMMA, PPO
from walk.env import make_env_cfg

parser = argparse.ArgumentParser()
parser.add_argument("--robots", type=int, default=2048)
parser.add_argument("--steps", type=int, default=2500, help="learning steps")
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--name", default="my_ppo")
parser.add_argument("--no-brakes", action="store_true", help="no clip, and never slow down")
args = parser.parse_args()
configure_torch_backends()
torch.manual_seed(args.seed)
TICKS = 24  # half a second of practice between two updates


def save(brain, path, step):
    """The same names as in rsl_rl, so play.py can load it."""
    a = {f"mlp.{k}": v for k, v in brain.actor.state_dict().items()}
    s = brain.scale_a
    a |= {"obs_normalizer._mean": s.mean, "obs_normalizer._var": s.var, "obs_normalizer._std": s.var.sqrt()}
    a |= {"obs_normalizer.count": torch.tensor(s.count), "distribution.std_param": brain.noise.detach()}
    torch.save({"actor_state_dict": a, "iter": step, "infos": None}, path)


cfg = make_env_cfg("full", args.robots)
cfg.seed = args.seed
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
seen, _ = env.reset()
env.episode_length_buf = torch.randint_like(env.episode_length_buf, high=int(env.max_episode_length))
brain = PPO(seen["actor"].shape[1], seen["critic"].shape[1], env.action_manager.total_action_dim).to("cuda:0")
if args.no_brakes:
    ppo.EPSILON = 1e9
    brain.keep_steps_small = lambda *_: None
folder = Path("logs") / args.name
folder.mkdir(parents=True, exist_ok=True)
graph, start = SummaryWriter(str(folder)), time.time()
score, length = torch.zeros(args.robots, device="cuda:0"), torch.zeros(args.robots, device="cuda:0")
scores, lengths = [], []

for step in range(args.steps):
    memory = {k: [] for k in ("seen_a", "seen_c", "action", "chance", "middle", "width", "expected", "points", "ended")}

    # 1. Practise: every robot acts for half a second, and we write everything down
    with torch.no_grad():
        for _ in range(TICKS):
            curve = brain.choice(seen["actor"])
            action = curve.sample()
            expected = brain.expect(seen["critic"])
            after, points, fell, time_up, _ = env.step(action)
            note = (seen["actor"], seen["critic"], action, curve.log_prob(action).sum(-1), curve.mean, curve.stddev)
            # when only the time is up, the robot did nothing wrong: give it the points it still expected
            note += (expected, points + GAMMA * expected * time_up, (fell | time_up).float())
            for k, v in zip(memory, note):
                memory[k].append(v.clone())
            brain.scale_a.learn(after["actor"])
            brain.scale_c.learn(after["critic"])
            seen, score, length = after, score + points, length + 1
            done = fell | time_up
            scores += score[done].tolist()
            lengths += length[done].tolist()
            score[done], length[done] = 0, 0

        # 2. Judge: which actions were better than the critic expected?
        m = {k: torch.stack(v) for k, v in memory.items()}
        m["advantage"] = brain.advantages(m["points"], m["expected"], m["ended"], brain.expect(seen["critic"]))
        m["real"] = m["advantage"] + m["expected"]
        m = {k: v.flatten(0, 1) for k, v in m.items()}

    # 3. Learn: do more of what was better, in small steps
    actor_score, critic_error = brain.update(m)

    scores, lengths = scores[-100:], lengths[-100:]
    if scores:
        graph.add_scalar("Train/mean_reward", sum(scores) / len(scores), step)
        graph.add_scalar("Train/mean_episode_length", sum(lengths) / len(lengths), step)
    graph.add_scalar("Loss/value", critic_error, step)
    graph.add_scalar("Loss/learning_rate", brain.lr, step)
    graph.add_scalar("Policy/mean_std", brain.noise.mean().item(), step)
    if step % 100 == 0 or step == args.steps - 1:
        save(brain, folder / f"model_{step}.pt", step)
    if step % 10 == 0 and scores:
        minutes = (time.time() - start) / 60
        print(f"step {step:4d}  {minutes:5.1f} min  score {sum(scores) / len(scores):6.2f}  stays up {sum(lengths) / len(lengths) * env.step_dt:5.2f} s", flush=True)

print(f"\nDone. Watch it walk:\n  uv run play.py --checkpoint {folder}/model_{args.steps - 1}.pt")
