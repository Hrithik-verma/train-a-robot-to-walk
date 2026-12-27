# Lesson 2: Rewards, or how to say what you want

PPO only makes the score go up. The rewards *are* the task. All of them are in [`walk/rewards.py`](../walk/rewards.py).

Every reward follows one of two patterns:

- **"Be close to this"**: `exp(-error / tolerance²)`. 1.0 when perfect, near 0 when far off. Positive weight.
- **"Don't do this"**: a cost that grows when things get worse. Negative weight.

| Reward | Weight | In plain words |
|---|---:|---|
| `follow_speed` | +2.0 | move at the speed I asked for |
| `follow_turn` | +2.0 | turn at the rate I asked for |
| `stay_upright` | +1.0 | keep the chest pointing up |
| `natural_pose` | +1.0 | keep joints near the standing pose (knees get more freedom than the waist) |
| `drag_feet` | −2.0 | a moving foot should be about 10 cm up |
| `slip` | −0.1 | don't slide a foot that is on the ground |
| `jerky_moves` | −0.1 | don't change motor commands suddenly |
| `joint_limits` | −1.0 | don't push joints past their range |
| `hit_itself` | −1.0 | don't bump into yourself |

## Two tricks our robot found

**Trick 1: fall fast (first ~5 minutes).** An untrained robot is jerky, so its score is negative. Falling ends the try, and the losses stop. In one minute, tries got *shorter*, from about 1.1 s to 0.13 s, and the score got *better*, from about −5.5 to −0.5.

**Trick 2: stand still (until about minute 23).** Standing earns about 4.0 of 6 points with no risk:

| | `follow_speed` | `follow_turn` | `stay_upright` | `natural_pose` | total |
|---|---:|---:|---:|---:|---:|
| Standing still | 0.2 | 1.9 | 1.0 | 1.0 | **4.0** |
| Walking (final) | 1.9 | 1.9 | 1.0 | 0.9 | **5.4** |

(Totals include the small costs. Asked speed: 0.8 m/s.)

In our run it got out of both by itself. If yours does not, ask: **how many points does doing nothing earn?**
Then give the goal more weight, or the "looks nice" rewards less.

## Remove a reward and see what breaks

```bash
uv run train.py --without jerky_moves
uv run train.py --without drag_feet slip
```

One training run each, about an hour. Tested at 0.8 m/s:

| | All rewards | Without `jerky_moves` | Without `drag_feet` and `slip` |
|---|---:|---:|---:|
| Falls after, at 1 minute of training | 0.13 s | 1.5 s | 0.13 s |
| Speed at the end | 0.69 m/s | 0.52 m/s | 0.68 m/s |
| How often a joint changes direction | 8 per second | 32 per second | 9 per second |
| Feet lift | 7 cm | 3 cm | 5 cm |

- `jerky_moves` causes trick 1. Without it, the robot never learns to fall fast. But at the end it shakes everywhere.
- The feet rewards matter less than we thought on this flat floor. The robot lifts its feet a bit lower and slides about twice as much.

## Try it

1. Train with only the goal: `uv run train.py --rewards goal`. Watch how it moves.
2. Change `height` in `drag_feet` from 0.10 to 0.20.
3. Remove another reward with `--without`. Guess first, then look.
