"""PPO in one file. Read it from top to bottom: act -> advantages -> update.

This is the same algorithm that train.py uses (from the rsl_rl library), written as short as possible.
The settings are the same too, so you can compare the two.
"""

import torch
from torch import nn

GAMMA = 0.99  # how much a point later is worth, compared with a point now
LAMBDA = 0.95  # how far we look ahead when we judge one action
EPSILON = 0.2  # how far one update may change the actor
ENTROPY = 0.01  # a small bonus for trying different things


def network(inputs, outputs):
    """The same small brain as in lesson 5: three layers with a bend, then the answer."""
    return nn.Sequential(
        nn.Linear(inputs, 512), nn.ELU(),
        nn.Linear(512, 256), nn.ELU(),
        nn.Linear(256, 128), nn.ELU(),
        nn.Linear(128, outputs),
    )  # fmt: skip


class Scale(nn.Module):
    """Keeps a running average, so that every input has about the same size."""

    def __init__(self, size):
        super().__init__()
        self.register_buffer("mean", torch.zeros(1, size))
        self.register_buffer("var", torch.ones(1, size))
        self.count = 0

    def forward(self, x):
        return (x - self.mean) / (self.var.sqrt() + 0.01)

    def learn(self, x):
        self.count += len(x)
        rate, step = len(x) / self.count, x.mean(0, keepdim=True) - self.mean
        self.mean += rate * step
        self.var += rate * (x.var(0, keepdim=True, unbiased=False) - self.var + step * (x.mean(0, keepdim=True) - self.mean))


class PPO(nn.Module):
    def __init__(self, actor_inputs, critic_inputs, motors):
        super().__init__()
        self.actor = network(actor_inputs, motors)  # what to do
        self.critic = network(critic_inputs, 1)  # how many points do I expect from here?
        self.noise = nn.Parameter(torch.ones(motors))  # how much the actor tries around its answer
        self.scale_a, self.scale_c = Scale(actor_inputs), Scale(critic_inputs)
        self.lr = 0.001
        self.adam = torch.optim.Adam([*self.actor.parameters(), self.noise, *self.critic.parameters()], lr=self.lr)

    def choice(self, seen):
        """A bell curve for every motor: the middle is the actor's answer, the width is the noise."""
        middle = self.actor(self.scale_a(seen))
        return torch.distributions.Normal(middle, self.noise.expand_as(middle))

    def expect(self, seen):
        return self.critic(self.scale_c(seen)).squeeze(-1)

    # --- 1. how good was every action? ---------------------------------------

    def advantages(self, points, expected, ended, expected_after):
        """What the robot got, minus what the critic expected. We go backwards in time."""
        result, later, after = torch.zeros_like(points), 0.0, expected_after
        for t in reversed(range(len(points))):
            alive = 1.0 - ended[t]
            surprise = points[t] + GAMMA * after * alive - expected[t]
            later = surprise + GAMMA * LAMBDA * alive * later
            result[t], after = later, expected[t]
        return result

    # --- 2. change the actor and the critic, a little ------------------------

    def update(self, m, rounds=5, parts=4):
        """m is the memory of the last half second of all robots."""
        advantage = (m["advantage"] - m["advantage"].mean()) / (m["advantage"].std() + 1e-8)
        for _ in range(rounds):
            for i in torch.randperm(len(advantage), device=advantage.device).chunk(parts):
                new = self.choice(m["seen_a"][i])
                self.keep_steps_small(new, m["middle"][i], m["width"][i])

                # the ratio: chance of this action now / chance of it before
                ratio = torch.exp(new.log_prob(m["action"][i]).sum(-1) - m["chance"][i])
                clipped = ratio.clamp(1 - EPSILON, 1 + EPSILON)
                actor_score = torch.min(ratio * advantage[i], clipped * advantage[i]).mean()

                # the critic learns to guess better, also in small steps
                guess, old_guess, real = self.expect(m["seen_c"][i]), m["expected"][i], m["real"][i]
                small = old_guess + (guess - old_guess).clamp(-EPSILON, EPSILON)
                critic_error = torch.max((guess - real) ** 2, (small - real) ** 2).mean()

                loss = -actor_score + critic_error - ENTROPY * new.entropy().sum(-1).mean()
                self.adam.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_([*self.actor.parameters(), self.noise], 1.0)
                nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
                self.adam.step()
        return actor_score.item(), critic_error.item()

    @torch.no_grad()
    def keep_steps_small(self, new, middle, width):
        """Did the actor change too much? Then take smaller steps. Almost nothing? Then bigger ones."""
        change = torch.log(new.stddev / width) + (width**2 + (middle - new.mean) ** 2) / (2 * new.stddev**2) - 0.5
        change = change.sum(-1).mean()
        if change > 0.02:
            self.lr = max(1e-5, self.lr / 1.5)
        elif 0 < change < 0.005:
            self.lr = min(1e-2, self.lr * 1.5)
        for group in self.adam.param_groups:
            group["lr"] = self.lr
