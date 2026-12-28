# Tuning motors in MuJoCo

Lesson 3 explains the idea of PD control: a spring (Kp) and a brake (Kd). Here we let MuJoCo do it, and choose the numbers.

## From `<motor>` to `<position>`

```xml
<actuator>
  <position joint="elbow" kp="40" kv="4" forcerange="-25 25"/>
</actuator>
```

- With `<motor>`, `data.ctrl` is a **torque** (Nm). With `<position>`, it is an **angle** in radians. 1 radian ≈ 57°.
- `kv` is the brake. It is the same thing as Kd.

The file is [`first_robot/4_position.xml`](../first_robot/4_position.xml).

## 1. Kp: from the weight and the error you accept

Holding 1 kg on a 0.4 m arm needs about 4 Nm. Say 0.1 rad (6°) too low is fine.

Kp = 4 ÷ 0.1 = **40**

| Kp | hangs too low by |
|---:|---:|
| 10 | 21° |
| 40 | 5.6° |
| 200 | 1.1° |

## 2. Kv: until it stops without swinging (Kp = 40)

| Kv | what happens |
|---:|---|
| 0 | keeps swinging |
| 1 | 35° past the target, 1.1 s to settle |
| 4 | there in 0.24 s |
| 15 | never goes past, but needs 1.3 s |

Shortcut: `dampratio="1"` instead of `kv`. MuJoCo then calculates the brake, about 5 for this arm.

## 3. The limit: `forcerange`

With Kp = 200 and an error of 90° (1.57 rad), the spring asks for 200 × 1.57 = 314 Nm. A small motor gives maybe 25.
With a limit of 2 Nm the arm never gets up, because the weight needs 4. No Kp can fix that.

## Too much brake

Kv = 200 makes the torque jump from one direction to the other in every step: the motor is updated only once per step, so it brakes too much and has to correct.
Without a limit, the simulation explodes after 0.03 s.

```bash
uv run motors/tune.py                                 # good
uv run motors/tune.py --kp 10 --kv 2.5                # hangs low
uv run motors/tune.py --kv 0                          # keeps swinging
uv run motors/tune.py --kp 200 --kv 11 --limit 2      # motor too weak
uv run motors/tune.py --kp 200 --kv 200 --limit 1e9   # explodes
```

## The whole robot is a chain of springs

[`motors/stand_mujoco.py`](../motors/stand_mujoco.py) adds 29 `<position>` motors to the G1 and asks for one standing pose.

| what is stiffer | result |
|---|---|
| nothing | falls after 1.8 s |
| only the ankles, 6x | falls after 1.4 s, backwards |
| legs and waist, 3x | falls after 2.2 s |
| legs and waist, 4x | falls after 2.7 s |
| legs and waist, 5x | **stands** |

### Why 5x? The same recipe, joint by joint

**Knee: load ÷ error.** In this pose each knee holds about 9 Nm. We accept 1° = 0.0175 rad.
Kp = 9 ÷ 0.0175 ≈ **500**. The normal knee has 99, so about 5x.

**Ankle: it must be stronger than the falling body.** The robot is like a broom standing on your hand: when it leans, its own weight pulls it further.
33.3 kg × 9.81 × 0.63 m = 206 Nm per radian, so **103 for each ankle**. With a smaller Kp the weight wins. The normal ankle has 28.5, and 5x is 142.

**Hip and waist** hold only 1 or 2 Nm, but they are in the same chain: when they bend, the body moves and the ankle has to save it.

**Brake:** Kp × 5 means Kv × √5 (about 2.2), so the joint stops in the same calm way as before.

**Limit:** it comes from the real motor, so don't change it. Here the knee needs at most 16 of 139 Nm, the ankle 16 of 50.

**Then check every joint** (asked angle − real angle, legs and waist 5x):

| hip | waist | knee | ankle |
|---:|---:|---:|---:|
| 0.3° | 0.9° | 1.1° | 3.4° |

For walking we go back to the soft, normal numbers: the brain moves the targets 50 times a second and corrects the errors.

### A chain

Ankle, knee, hip and waist carry the body one after the other. If only the ankles are stiff, the knees and the waist still bend, the body leans back, and the ankles cannot save it.
The arms do not carry the robot, so they can stay soft.

```bash
uv run motors/stand_mujoco.py
uv run motors/stand_mujoco.py --joints ankle --stiff 6
uv run motors/stand_mujoco.py --joints "ankle|knee|hip|waist" --stiff 5
uv run motors/stand_mujoco.py --joints "ankle|knee|hip|waist" --stiff 5 --push 0.6   # falls again
```

It still knows only one pose. Choosing new angles all the time is the job of the brain.
