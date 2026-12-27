"""The rewards. This is the file to read, change and break.

A reward function looks at every robot at once and returns one number per robot.
50 times a second, each robot gets:   score = sum(weight * reward)

  positive weight  -> "do more of this"
  negative weight  -> "do less of this"
"""

import torch
from mjlab.managers.reward_manager import RewardTermCfg as Reward
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse

FEET = ("left_foot", "right_foot")


# --- 1. THE GOAL -------------------------------------------------------------


def follow_speed(env, tolerance):
    """1.0 when the robot moves exactly as fast as we asked, close to 0 when far off."""
    wanted = env.command_manager.get_command("twist")[:, :2]  # forward, sideways (m/s)
    actual = env.scene["robot"].data.root_link_lin_vel_b  # real speed, seen from the robot
    error = torch.sum((wanted - actual[:, :2]) ** 2, dim=1) + actual[:, 2] ** 2
    return torch.exp(-error / tolerance**2)


def follow_turn(env, tolerance):
    """Same idea for turning speed."""
    wanted = env.command_manager.get_command("twist")[:, 2]  # turn (rad/s)
    actual = env.scene["robot"].data.root_link_ang_vel_b
    error = (wanted - actual[:, 2]) ** 2 + torch.sum(actual[:, :2] ** 2, dim=1)
    return torch.exp(-error / tolerance**2)


# --- 2. THE BODY -------------------------------------------------------------


def stay_upright(env, tolerance, body):
    """1.0 when the chest points straight up."""
    robot = env.scene["robot"].data
    chest = robot.body_link_quat_w[:, body.body_ids].squeeze(1)
    down = quat_apply_inverse(chest, robot.gravity_vec_w)  # (0, 0, -1) when upright
    tilt = torch.sum(down[:, :2] ** 2, dim=1)
    return torch.exp(-tilt / tolerance**2)


class natural_pose:
    """1.0 when the joints stay near the normal standing pose.

    Each joint gets its own freedom: knees may bend a lot, the waist only a little.
    """

    def __init__(self, cfg, env):
        robot = env.scene["robot"]
        _, names = robot.find_joints(".*")
        freedom = cfg.params["freedom"]
        import re

        values = [next(v for k, v in freedom.items() if re.search(k, n)) for n in names]
        self.freedom = torch.tensor(values, device=env.device)
        self.standing = robot.data.default_joint_pos

    def __call__(self, env, freedom):
        error = env.scene["robot"].data.joint_pos - self.standing
        return torch.exp(-torch.mean((error / self.freedom) ** 2, dim=1))


# --- 3. THE FEET -------------------------------------------------------------


def _asked_to_move(env):
    return (env.command_manager.get_command("twist").norm(dim=1) > 0.05).float()


def drag_feet(env, height, feet):
    """Cost: a foot that moves fast while it is not at the right height."""
    foot_height = env.scene["foot_height_scan"].data.heights
    foot_speed = env.scene["robot"].data.site_lin_vel_w[:, feet.site_ids, :2].norm(dim=-1)
    return torch.sum((foot_height - height).abs() * foot_speed, dim=1) * _asked_to_move(env)


def slip(env, feet):
    """Cost: a foot that slides while it touches the ground."""
    touching = (env.scene["feet_ground_contact"].data.found > 0).float()
    foot_speed = env.scene["robot"].data.site_lin_vel_w[:, feet.site_ids, :2].norm(dim=-1)
    return torch.sum(foot_speed**2 * touching, dim=1) * _asked_to_move(env)


# --- 4. THE MOTORS -----------------------------------------------------------


def jerky_moves(env):
    """Cost: big changes between one motor command and the next."""
    now, before = env.action_manager.action, env.action_manager.prev_action
    return torch.sum((now - before) ** 2, dim=1)


def joint_limits(env):
    """Cost: pushing a joint past its safe range."""
    robot = env.scene["robot"].data
    q, limit = robot.joint_pos, robot.soft_joint_pos_limits
    return torch.sum((limit[..., 0] - q).clamp(min=0) + (q - limit[..., 1]).clamp(min=0), dim=1)


def hit_itself(env):
    """Cost: the robot's own arms or legs bump into each other."""
    force = env.scene["self_collision"].data.force_history.norm(dim=-1)
    return (force > 10.0).any(dim=1).sum(dim=-1).float()


# --- THE LISTS ---------------------------------------------------------------

FREEDOM = {  # how far each joint may move from standing (radians)
    "hip_pitch": 0.30, "hip_roll": 0.15, "hip_yaw": 0.15,
    "knee": 0.35, "ankle_pitch": 0.25, "ankle_roll": 0.10,
    "waist_yaw": 0.20, "waist_roll": 0.08, "waist_pitch": 0.10,
    "shoulder_pitch": 0.15, "shoulder_roll": 0.15, "shoulder_yaw": 0.10,
    "elbow": 0.15, "wrist": 0.30,
}  # fmt: skip


def goal():
    """Only what we want. Nothing about HOW to walk."""
    return {
        "follow_speed": Reward(func=follow_speed, weight=2.0, params={"tolerance": 0.5}),
        "follow_turn": Reward(func=follow_turn, weight=2.0, params={"tolerance": 0.7}),
    }


def full():
    """The goal, plus how a good walk looks."""
    chest = SceneEntityCfg("robot", body_names=("torso_link",))
    feet = SceneEntityCfg("robot", site_names=FEET)
    return {
        **goal(),
        "stay_upright": Reward(func=stay_upright, weight=1.0, params={"tolerance": 0.45, "body": chest}),
        "natural_pose": Reward(func=natural_pose, weight=1.0, params={"freedom": FREEDOM}),
        "drag_feet": Reward(func=drag_feet, weight=-2.0, params={"height": 0.10, "feet": feet}),
        "slip": Reward(func=slip, weight=-0.1, params={"feet": feet}),
        "jerky_moves": Reward(func=jerky_moves, weight=-0.1),
        "joint_limits": Reward(func=joint_limits, weight=-1.0),
        "hit_itself": Reward(func=hit_itself, weight=-1.0),
    }


REWARDS = {"goal": goal, "full": full}
