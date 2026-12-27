# Lesson 0: your first MuJoCo robot

MuJoCo is a physics simulator. It needs two things: a **text file** that says what exists, and a few lines of **Python** that make time move.
You don't need a GPU for this lesson. If you only want to try it, `pip install mujoco` is enough: run the files with `python` instead of `uv run`.

## The words

| Word | What it is |
|---|---|
| `worldbody` | the world. Everything goes inside it |
| `body` | a thing with a position |
| `geom` | a shape: plane, box, sphere, capsule. It also gives the mass |
| `joint` | lets a body move. No joint: the body is **glued to the world** |
| `freejoint` | move and turn in every direction |
| `hinge` | turn around one line only, like a door. The line is the `axis` |
| `actuator` | makes a joint move. `motor` = we choose the torque |

Bodies go inside bodies. A forearm inside an upper arm moves together with it. The G1 is made the same way: pelvis > hip > knee > ankle.

## Three files

```bash
uv run first_robot/run.py first_robot/1_box.xml                # a box falls
uv run first_robot/run.py first_robot/2_arm.xml                # an arm swings
uv run first_robot/run.py first_robot/3_motor.xml --torque 2   # lifts a little, the weight wins
uv run first_robot/run.py first_robot/3_motor.xml --torque 5   # spins like a propeller
uv run first_robot/g1.py                                       # a humanoid with joints but no motors: it drops
```

**Common mistake:** `size="0.1 0.1 0.1"` makes a box that is **20 cm** wide. MuJoCo measures from the center to the side.

## Model and data

- `model`: what never changes. Shapes, masses, joints.
- `data`: what changes. Positions, speeds, forces.
- `mj_step(model, data)`: moves time forward by one step, 0.002 seconds here. 500 steps = 1 second.

## Inside one step

1. Add up the **forces**: gravity, motors, contacts. Force ÷ mass = acceleration.
2. The acceleration changes the **speed**.
3. The speed changes the **position**. Then again from 1.

For the 1 kg box, gravity is 9.81 m/s². In one step the speed grows by 9.81 × 0.002 = **0.0196 m/s**.
After 200 steps (0.4 s) it falls at 200 × 0.0196 = **3.92 m/s**. After 0.43 s it touches the floor.
Then the floor pushes back with 9.81 N, the same as the weight, and the box stays there.

## Why 2 Nm is not enough

Holding the arm straight out needs mass × gravity × length = 1 × 9.81 × 0.4 = **3.9 Nm** (plus a little for the arm itself).
And a motor only twists. It does not know where to stop. That is the job of [PD control](03_motors.md).

## Two robots in one file

The G1 file has the robot you **see** and the robot that **touches**:

| | Made of | Contact |
|---|---|---|
| what you see | 35 meshes, 393,270 triangles | off: `contype="0" conaffinity="0"` |
| what touches | 33 simple shapes (31 capsules, 2 spheres) | on: `contype="1" conaffinity="1"` |

Each foot is 7 thin capsules.

**Why simple shapes?** The check is easy. For two side-by-side capsules: distance between the center lines, minus both radiuses.
20 − 6 − 5 = 9 cm of gap. 10 − 6 − 5 = −1 cm, so they touch.

**Can't we use the mesh?** We can, but MuJoCo does not use its real shape. It uses the **convex hull**: the mesh wrapped in plastic, so every hole is closed.

```bash
uv run first_robot/cup.py           # the cup is one mesh: the ball stops on top, in the air
uv run first_robot/cup.py --boxes   # the cup is 16 boxes and a bottom: the ball falls inside
```

If we wrap every part of the G1 like this, the shin and the foot already overlap by 2 cm before it moves,
and finding the contacts took about 9 times longer (measured on one CPU core, same poses).

**The rule:** first try a simple shape. A strange shape without holes, like a rock or a tool: convex hull. A shape with a hole: build it from many small pieces.

## Try it

1. Delete `<freejoint/>` from `1_box.xml`. What happens?
2. Change `axis="0 -1 0"` to `axis="0 0 1"` in `2_arm.xml`. Why does the arm stay still now? (Which way does gravity pull?)
3. Which `--torque` is just enough to bring the arm all the way around?
