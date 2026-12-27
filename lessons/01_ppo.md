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

## What PPO does not do

PPO does not know what walking is. It only pushes the score up.
**You** decide what the score is. That is [lesson 2](02_rewards.md).

## Where it is in the code

The settings are in `unitree_g1_ppo_runner_cfg()` from mjlab, loaded in [`walk/env.py`](../walk/env.py):
`clip_param=0.2`, `num_steps_per_env=24`, `gamma=0.99`. The PPO code itself is [rsl_rl](https://github.com/leggedrobotics/rsl_rl).

Paper: Schulman et al., 2017, [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347).
