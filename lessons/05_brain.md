# Lesson 5: inside the robot's brain

The trained robot has a small neural network as its brain. **99 numbers go in, 29 numbers come out, 50 times a second.**
Here you run it in plain NumPy, on any computer. No GPU, no PyTorch: [`brain/run_brain.py`](../brain/run_brain.py).

```bash
uv run brain/run_brain.py                 # walks at 0.8 m/s
uv run brain/run_brain.py --speed 0       # stands
uv run brain/run_brain.py --hide last     # hide one input and see what happens
```

## The 99 inputs

| Input | Numbers |
|---|---:|
| how fast the body moves (forward, sideways, up) | 3 |
| how fast it turns | 3 |
| which way is down (this is the tilt) | 3 |
| joint angles, measured from the standing pose | 29 |
| joint speeds | 29 |
| what the brain said last time | 29 |
| our command (forward, sideways, turn) | 3 |
| **total** | **99** |

There is no camera. The robot walks blind.

- **Body speed** (m/s): x = forward, y = left, z = up. While walking: 0.71, 0.01, 0.03.
- **Turning** (rad/s): roll = to the side, pitch = forward or back, yaw = left or right. These are speeds, not angles.
- **Which way is down**: like a weight on a string inside the robot. Standing straight: (0, 0, −1). Leaning 10° forward: (0.17, 0, −0.98). A real robot measures it with an IMU.
- **Its last answer**: a leg needs time to move. The brain asks the knee for 66°, and 20 ms later the knee is only at 55°. Without its last answer, the brain cannot know that the leg is still on the way.

## One neuron, with small numbers

Two inputs: tilt = 0.2, speed = 1. Weights: 3 and 0.5. Bias: −0.1.

0.2 × 3 + 1 × 0.5 − 0.1 = 0.6 + 0.5 − 0.1 = **1.0**

The **bias** is always added, even when all inputs are zero. It decides how early the neuron wakes up.

Then the **activation function** (here ELU): a plus number stays, a minus number is squashed so it never goes below −1.
Without this bend, many layers can do no more than one layer: line + line = one more line.

| Function | Output | |
|---|---|---|
| sigmoid | 0 … 1 | flat at both ends, so it learns slowly there |
| tanh | −1 … 1 | flat at both ends |
| **ELU** | −1 … ∞ | keeps going up on the plus side |

How the weights and biases are found (loss and optimizer) is in [lesson 1](01_ppo.md).

## The whole brain

99 → 512 → 256 → 128 → 29. That is 219,165 learned numbers, and this code:

```python
for i, (weights, bias) in enumerate(self.layers):
    x = weights @ x + bias
    if i < 3:
        x = np.where(x > 0, x, np.exp(np.minimum(x, 0)) - 1)
```

Before the first layer, every input is shifted and scaled, so that all of them have about the same size.

## What comes out

Each output says how far to move one joint away from the standing pose: `target = standing + scale * output`.

Right knee, in the middle of a step: the brain says 1.23. For the knee, 1 means 20°, so that is 25°. Standing is 38°. New target: **63°**.
The target goes to the `<position>` motor from [lesson 4](04_tuning.md).

## Hide one input

The robot walks, then one input is replaced by its average from the training. So if we hide the tilt, the brain always hears "you are standing straight".
We start a clock at that moment and stop it when the robot falls. A short time means: this input is important. Average of 20 tries each:

| Hidden | What happens |
|---|---|
| its own last answer | falls after 0.9 s |
| joint angles | falls after 1.5 s |
| body speed | falls after 2.0 s |
| tilt | falls after 4.0 s |
| turning | keeps walking |
| joint speeds | keeps walking |
| our command | stops and stands |

(This is for our trained robot. Another training can give another answer.)

## Try it

1. `--turn 0.5`: does it walk in a circle?
2. `--speed 1.5`: how fast can it really go? Look at the distance it prints.
3. In `walk()`, change the tilt numbers while the robot stands (use `trick`). Tell it "you lean forward". What does it do?
