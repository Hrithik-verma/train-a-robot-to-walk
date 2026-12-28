"""The world the robot practises in, and the settings of the learning algorithm."""

import torch
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.velocity.config.g1.env_cfgs import unitree_g1_flat_env_cfg
from mjlab.tasks.velocity.config.g1.rl_cfg import unitree_g1_ppo_runner_cfg

from walk.rewards import REWARDS


def make_env_cfg(rewards="full", num_robots=2048, play=False):
    """Unitree G1 on flat ground.

    We borrow the robot, the sensors and the resets from mjlab,
    then swap in our own rewards.
    """
    cfg = unitree_g1_flat_env_cfg(play=play)
    cfg.rewards = REWARDS[rewards]()
    cfg.scene.num_envs = num_robots
    return cfg


def ease_in(cfg, name, steps):
    """Start one reward at 0 and raise it to its full weight during the first learning steps."""
    full_weight = cfg.rewards[name].weight

    def raise_weight(env, env_ids):
        progress = min(1.0, env.common_step_counter / (24 * steps))  # 24 ticks per learning step
        weight = env.reward_manager.get_term_cfg(name).weight = full_weight * progress
        return torch.tensor(weight)

    cfg.curriculum[f"ease_in_{name}"] = CurriculumTermCfg(func=raise_weight)
    cfg.rewards[name].weight = full_weight * 1e-6  # almost 0 at the start


def make_ppo_cfg(steps=2500):
    """PPO, the learning algorithm. The brain is a small network: 512 -> 256 -> 128."""
    cfg = unitree_g1_ppo_runner_cfg()
    cfg.max_iterations = steps
    cfg.save_interval = 100
    cfg.logger = "tensorboard"
    return cfg


def always_walk(cfg, speed):
    """For testing: ask every robot to walk straight ahead at one speed."""
    twist = cfg.commands["twist"]
    twist.ranges.lin_vel_x = (speed, speed)
    twist.ranges.lin_vel_y = (0.0, 0.0)
    twist.heading_command = True  # keep facing the same way: small turns fix any drift
    twist.ranges.heading = (0.0, 0.0)
    twist.rel_heading_envs = 1.0
    twist.rel_standing_envs = 0.0
    twist.rel_forward_envs = 0.0
    twist.resampling_time_range = (1e9, 1e9)
    return cfg


def load_policy(checkpoint, env_cfg, device="cuda:0", render_mode=None):
    """Build the world and load a trained brain into it."""
    from dataclasses import asdict

    ppo = make_ppo_cfg()
    env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=render_mode)
    env = RslRlVecEnvWrapper(env, clip_actions=ppo.clip_actions)
    runner = MjlabOnPolicyRunner(env, asdict(ppo), device=device)
    runner.load(str(checkpoint), load_cfg={"actor": True}, strict=True, map_location=device)
    return env, runner.get_inference_policy(device=device)
