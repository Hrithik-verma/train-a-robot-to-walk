# Lesson 1: PPO, the algorithm that does the learning

**PPO** (Proximal Policy Optimization) answers one question:
*the robot just tried something. Should it do that more, or less, and by how much?*

## Two small networks

| | Sees | Gives |
|---|---|---|
| **Actor** (the policy, π) | 99 numbers: speed, tilt, joint angles, last command, the speed you asked for | 29 joint targets, 50 times a second |
| **Critic** | the same, plus what the feet feel | one number: "how much score do I expect from here?" |

## The loop

1. 2,048 robots practise for 24 steps (about half a second each).
2. The critic says what it expected. Compare that with what really happened.
3. Better than expected: do it more often. Worse: do it less often.
4. Change the actor a **little**. Go back to 1.

## The equation

$$L(\theta)=\text{average of}\;\min\big(\,r\,A,\;\;\text{clip}(r,\,1-\varepsilon,\,1+\varepsilon)\,A\,\big)$$

- **θ**: the weights of the actor. Learning means changing θ so that L goes up.
- **A**, the advantage: what the robot got, minus what the critic expected. Plus means better than expected.
- **r**, the ratio: chance of this action with the **new** weights ÷ chance with the **old** weights. (Not the reward!)
- **ε** (epsilon): how far one update may go. We use 0.2.
- **clip**: keep r between 0.8 and 1.2.
- **min**: of the two scores, believe the smaller one.

## Where every number comes from: one real step

One robot in the middle of our training, one step (0.02 s):

| Number | Where it comes from | Value |
|---|---|---:|
| expected before the step | the critic | 3.06 |
| points now | [`walk/rewards.py`](../walk/rewards.py): speed +0.034, upright +0.019, pose +0.014, jerky moves −0.029, ... | 0.04 |
| expected after the step | the critic again, from the new place | 3.22 |
| gamma | our setting | 0.99 |
| **surprise** | 0.04 + 0.99 × 3.22 − 3.06 | **+0.17** |

**gamma, the discount.** Points that come later count less: × 0.99 for every step. After 1 second (50 steps) a point is worth 0.6, after 5 seconds 0.08.

**How does the critic learn its guess?** At the start it is random. Its loss is (guess − what really came)². In our training:

| Round | Critic's guess | Really |
|---:|---:|---:|
| 1 | 0.03 | −0.82 |
| 2 | −0.42 | −1.26 |
| 6 | −2.09 | −2.40 |
| 11 | −2.37 | −2.40 |

"Really" = the points of this half second, plus the critic's guess for the rest.

**lambda.** Bad news comes in one moment, but the steps before it matter too. So every step also gets a part of the surprise that came after it, × 0.99 × 0.95 for every step back. The sum is the **advantage**.

**When the practice stops:** after a fall nothing comes later, so the expected points are lost (`alive = 0`). When only the 20 seconds are over, the robot did nothing wrong, so it gets the points that the critic still expected.

## With small numbers

One moment, two choices: step forward, or stand still. The old actor picks each with chance 0.5.
The robot stepped forward, and it went better than expected: A = +1.

| New chance of stepping | r | r × A | clipped × A | PPO counts |
|---|---|---|---|---|
| 0.5 | 1.0 | 1.0 | 1.0 | **1.0** |
| 0.6 | 1.2 | 1.2 | 1.2 | **1.2** |
| 0.8 | 1.6 | 1.6 | 1.2 | **1.2** |

Going from 0.6 to 0.8 earns nothing extra. So the actor has no reason to jump that far because of one lucky try.
That is the whole trick: **small, safe steps**.

(The real robot does not choose between two options. It chooses 29 joint targets, each from a bell curve. The equation is the same.)

## The loss and the optimizer

`loss = -actor_score + critic_error - ENTROPY * entropy`: do more of the good actions, guess better, and keep trying new things.
**Adam** is the optimizer. A weight that is always pushed in the same direction takes bigger steps; one that is pushed up and down takes smaller ones.
Every layer changes a little: 3 to 7% in the first round, about 1% or less after 100 rounds.

## Why small steps? On-policy, off-policy, offline

The notes come from the **old** brain. If the new brain is very different, they are not true anymore. So PPO uses them once and throws them away.

| | Learns from |
|---|---|
| **on-policy** (PPO) | only its own fresh notes |
| off-policy | old notes too, again and again |
| offline | only a recording, it never practises |

**The second brake, `keep_steps_small()`.** One round is 5 × 4 = 20 small changes. Before each one we measure how different the new brain already is (KL). Above 0.02: step size ÷ 1.5. Below 0.005: × 1.5.
In our first round KL was 0.06 after one change, and the step size went from 0.001 down to 0.00001.

## How often?

Every robot acts 50 times a second. One round = 24 steps × 2,048 robots = 49,152 notes, about 1.2 seconds on the computer, then one update.

## Is the new brain better?

The actor's loss stays close to 0 and tells you almost nothing. Look at the score, how long the robots stay up, and the critic's error ([lesson 6](06_train_and_fix.md)).

## PPO in one file

[`ppo/ppo.py`](../ppo/ppo.py) is the whole algorithm in 113 lines, with the same settings as the library. Read it from top to bottom:

| Step | Function | What happens |
|---|---|---|
| **Try** | `choice()` | the actor's answer, plus some noise |
| **Judge** | `advantages()` | what the robot got, minus what the critic expected |
| **Learn** | `update()` | ratio, clip, min, and then one small change |

```bash
uv run ppo/train.py                                       # about one hour on a low-end GPU
uv run play.py --checkpoint logs/my_ppo/model_2499.pt
uv run ppo/train.py --no-brakes                           # no clip, and never slow down
```

One training run each, tested at 0.8 m/s:

| | Speed | Points per second |
|---|---:|---:|
| `train.py` (rsl_rl library) | 0.69 m/s | 5.3 |
| `ppo/train.py` (our file) | 0.63 m/s | 5.2 |
| `ppo/train.py --no-brakes` | crashed after 5 minutes: the numbers became NaN | |

## What PPO does not do

PPO does not know what walking is. It only pushes the score up.
**You** decide what the score is. That is [lesson 2](02_rewards.md).

## Where it is in the code

The settings are in `unitree_g1_ppo_runner_cfg()` from mjlab, loaded in [`walk/env.py`](../walk/env.py):
`clip_param=0.2`, `num_steps_per_env=24`, `gamma=0.99`. The PPO that `train.py` uses is [rsl_rl](https://github.com/leggedrobotics/rsl_rl).

Paper: Schulman et al., 2017, [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347).
