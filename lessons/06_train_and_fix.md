# Lesson 6: train, read the graphs, fix it

```bash
uv run train.py                      # about one hour on a low-end GPU
uv run tensorboard --logdir logs     # in a second terminal: a graph for every number
```

## How to read a graph

Left to right is time: every point is one learning step. Bottom to top is the number we measure.
The real line always goes a bit up and down. Look at the smooth line, and ask only: *where is it going?*

| Graph in TensorBoard | What it tells you | Good direction |
|---|---|---|
| `Train/mean_reward` | the score: all points from the start until the robot falls or 20 seconds are over. Never look at it alone | up |
| `Train/mean_episode_length` | how long the robot stays up (50 = one second, 1000 = the full 20 seconds) | up |
| `Episode_Termination/fell_over` | how many robots fall in every step | down |
| `Episode_Reward/...` | every reward alone. Here you see *why* the score goes up | up, for your goal |
| `Episode_Metrics/mean_action_acc` | how much the motor commands change: does it shake? | stays low |
| `Policy/mean_std` | the noise: how far the robot tries around its answer | down |
| `Loss/value` | the error of the critic | small, and stays small |

# Problem 1: it learns to fall faster

## Why the score alone can lie

Our own training, first two minutes:

| Time | Score | Stays up |
|---|---:|---:|
| start | about −5.5 | 1.1 s |
| 1 minute | −0.5 | 0.13 s |

The score got better *because* the robot falls faster. You only see it when the two graphs are next to each other.

At 18 minutes it stays up for about 13 seconds, but `follow_speed` gets less than 20% of its points: it is mostly standing.
At 27 minutes `follow_speed` gets about 50%: it is walking.

## The fix: raise the punishment slowly

A new robot is always jerky, so `jerky_moves` takes points away from the first second. Without this reward, the robot shakes at the end ([lesson 2](02_rewards.md)). So we need it, but not at the start.

```bash
uv run train.py --ease-in jerky_moves
```

`ease_in()` in [`walk/env.py`](../walk/env.py) starts the weight at 0 and raises it to −0.1 during the first 1,500 learning steps.

| | Normal | `--ease-in jerky_moves` |
|---|---:|---:|
| Shortest time it stays up, first 10 minutes | 0.13 s | 1.1 s |
| `follow_speed` reaches 50% | 27 min | 20 min |
| Speed at the end (asked 0.8 m/s) | 0.69 m/s | 0.69 m/s |
| Points per second at the end | 5.3 | 5.3 |

One training run each. With another `--seed`, your numbers will be a bit different.

# Problem 2: it only stands

```bash
uv run train.py --weight follow_speed=0.1 follow_turn=0.1 --name weak_goal
```

We ask for 0.8 m/s and this robot does not take a single step. **The graph:** `follow_speed` stops at about 29% of its points and stays there for the rest of the hour, while `stay_upright` is at 99%.
The easy rewards are almost full and the goal is flat: walking is not worth it.

Don't judge too early: after 20 minutes, the healthy robot is also at only about 27%. The difference is what comes next. Its line keeps climbing, and this one stays flat.

**The fix**, in [`walk/rewards.py`](../walk/rewards.py): `follow_speed` weight 0.1 → **2.0**. Then the same line goes up to 76%.

# Problem 3: it shakes

`uv run train.py --without jerky_moves`: the score goes up and it stays up, so those graphs don't show the problem.

| After one hour | Without `jerky_moves` | With it (weight −0.1) |
|---|---:|---:|
| `mean_action_acc` | 1.9 → **8.0** | 1.9 → 0.66 |
| `mean_std` | 1.0 → 2.2 | 1.0 → 0.38 |

**The fix**, in `walk/rewards.py`: add `jerky_moves`. Still shaking? Make the weight a bit stronger.

# Problem 4: the training explodes

`uv run ppo/train.py --no-brakes`: the critic's error jumps to 16,000 after one minute, to 22 million after three, and after five minutes every number is NaN.

**The fix:** smaller steps. Look at `clip_param` (0.2), `desired_kl` (0.01) and `learning_rate`.

## If your robot has a problem

| What you see | Look here first |
|---|---|
| The critic's error explodes | the steps are too big: `clip_param`, `desired_kl`, `learning_rate` |
| It falls very fast | the punishments are too big at the start: `--ease-in` |
| It only stands still | the goal gives too few points, compared with doing nothing |
| It moves, but it shakes | make `jerky_moves` stronger |

Change **one** thing, then train again.

A graph is only a hint. Always play the brain and look at the robot: `uv run play.py --checkpoint logs/full/model_2499.pt`
