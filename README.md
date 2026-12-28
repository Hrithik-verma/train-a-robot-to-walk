# Train a robot to walk

Teach a humanoid robot (Unitree G1) to walk with reinforcement learning, **one reward at a time**.
Nobody programs a step: 2,048 robots practise at once in simulation, and after about an hour they walk.

![The trained robot walking](media/walk.gif)

## Quick start

You need Linux, an NVIDIA GPU, and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Hrithik-verma/train-a-robot-to-walk
cd train-a-robot-to-walk
uv sync                 # installs everything (about 8 GB)
uv run play.py          # watch the trained robot that comes with the project
```

Then train your own:

```bash
uv run train.py                  # all rewards, about 1 hour on a low-end GPU
uv run train.py --rewards goal   # only "go this fast". Watch what it does!
uv run push_test.py              # how hard can you push it?
```

Out of GPU memory? Add `--robots 1024`. No screen? `uv run play.py --video walk.mp4`.

The room in the viewer is decoration: the robot cannot touch it. `--plain` gives you the empty floor it trained on.
Our YouTube video shows the same simulated motion, drawn in Blender to look nicer.

## What to read

| File | What it is |
|---|---|
| [`first_robot/`](first_robot) | new to MuJoCo? A box, an arm and a motor, each in one small file. No GPU needed |
| [`walk/rewards.py`](walk/rewards.py) | **Start here.** The nine rewards, each a few lines |
| [`walk/env.py`](walk/env.py) | the world the robot practises in, and the PPO settings |
| [`walk/room.py`](walk/room.py) | the track, wall and crates you see in the viewer |
| [`train.py`](train.py) | make 2,048 robots, make a learner, practise |
| [`ppo/`](ppo) | PPO written from scratch in one short file, and a training script that uses it |
| [`lessons/00_first_robot.md`](lessons/00_first_robot.md) | your first MuJoCo robot, from an empty file |
| [`lessons/01_ppo.md`](lessons/01_ppo.md) | PPO, with one small worked example |
| [`lessons/02_rewards.md`](lessons/02_rewards.md) | the rewards, and the tricks the robot found |
| [`lessons/03_motors.md`](lessons/03_motors.md) | motors and PD control, with two small scripts in [`motors/`](motors) that need no GPU |
| [`lessons/04_tuning.md`](lessons/04_tuning.md) | tuning motors in MuJoCo: Kp, the brake, the limit, and why stiff ankles alone are not enough |
| [`lessons/05_brain.md`](lessons/05_brain.md) | the robot's brain in plain NumPy: 99 numbers in, 29 out. Hide an input and see what happens. No GPU needed |
| [`lessons/06_train_and_fix.md`](lessons/06_train_and_fix.md) | read the training graphs, and fix the falling trick with one small change |

## What we measured

One training run, seed 1, 2,500 learning steps, 57 minutes.

| Time | What the robot does |
|---|---|
| 2 min | falls as fast as it can, so it stops losing points |
| 7 to 23 min | stands still and ignores us |
| 27 min | first real steps |
| 57 min | walks at about 0.7 m/s when asked for 0.8 m/s |

Push test, 64 robots walking at 0.6 m/s, one sideways push each. We ran it four times: up to 2 m/s, almost nobody fell (0 or 1 of 32). Above 3 m/s, 7 to 13 of 16 fell. Your numbers will differ a little from run to run.

This is simulation only. We have not run it on a real robot.

## Thanks to

- [mjlab](https://github.com/mujocolab/mjlab) (Apache-2.0): the training environment, the G1 model setup, and the reward ideas this project rewrites in a simpler form
- [MuJoCo](https://github.com/google-deepmind/mujoco) and [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp): physics
- [RSL-RL](https://github.com/leggedrobotics/rsl_rl): PPO
- [Unitree](https://github.com/unitreerobotics): the G1 robot

Code in this repository: [MIT](LICENSE).
