# Lesson 3: Motors and PD control, or why your robot falls

The brain from lesson 1 does not control torque. 50 times a second it sends 29 **target angles**.
Something else must turn a target into motor torque. That is **PD control**:

$$\tau = K_p\,(q_{target} - q) - K_d\,\dot q$$

- **τ** (tau): the torque, how hard the motor twists (Nm)
- **q_target**: the angle we want. **q**: the angle now (radians)
- **q̇**: how fast the joint is turning now (rad/s)
- **Kp**: a spring. Further from the target, pull harder
- **Kd**: a brake. Moving faster, brake harder

## With small numbers

Kp = 40, Kd = 4. The joint is 0.5 rad from its target and already moving at 2 rad/s:

τ = 40 × 0.5 − 4 × 2 = 20 − 8 = **12 Nm**

## Try it: one motor, 1 kg

```bash
uv run motors/one_joint.py --kd 0         # no brake
uv run motors/one_joint.py --kp 10 --kd 2 # weak spring
uv run motors/one_joint.py                # Kp 40, Kd 4
uv run motors/one_joint.py --kp 200 --kd 10
```

| Kp | Kd | What happens (we ask for 0°) |
|---:|---:|---|
| 40 | 0 | swings and does not settle |
| 10 | 2 | hangs 21° too low |
| 40 | 4 | settles in about 0.2 s, hangs 5.6° low |
| 200 | 10 | hangs 1.1° low |

It always hangs a little low: at zero error the spring gives zero torque, but the weight still pulls.

## Try it: the whole robot, one fixed pose

```bash
uv run motors/stand.py --stiff 0             # motors off: collapses
uv run motors/stand.py                       # normal motors: tips over
uv run motors/stand.py --stiff 6             # 6x stiffer: stands
uv run motors/stand.py --stiff 6 --push 0.6  # ... until a small push
```

With normal motors most joints hold, but the robot **still falls**. The first weak point is the ankles (the knees and the waist matter too, see [lesson 4](04_tuning.md)).
Lean the robot by 1 degree: its weight pulls with about 3.5 Nm, and the two ankles together push back with only 1 Nm.
So a small lean becomes a bigger lean, and down it goes.

Stiffer motors can win that fight (6 Nm against 3.5), but only for small leans. After that it tips over the edge of its feet, whatever the motors do.

The trained brain uses the *same normal motors*, and survived every sideways push below 2.1 m/s (64 robots, standing).
The difference: it picks new targets 50 times a second.

**Motors reach the angle. The brain chooses the angle.**
