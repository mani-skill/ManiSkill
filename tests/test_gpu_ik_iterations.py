import copy

import gymnasium as gym
import pytest
import torch

import mani_skill.envs
from mani_skill.utils.geometry import rotation_conversions
from mani_skill.utils.structs.pose import Pose


@pytest.fixture(scope="module")
def gpu_ik_on_cpu():
    """the GPU sim IK solver of the Panda arm, set up on CPU tensors so it runs without a GPU"""
    env = gym.make(
        "PickCube-v1", control_mode="pd_ee_delta_pose", sim_backend="physx_cpu"
    )
    env.reset(seed=0)
    kinematics = copy.copy(env.unwrapped.agent.controller.controllers["arm"].kinematics)
    kinematics._setup_gpu()
    yield kinematics, env.unwrapped.agent.robot.get_qpos().clone()
    env.close()


def ee_pose(kinematics, qpos):
    mat = kinematics.pk_chain.forward_kinematics(
        qpos[:, kinematics.active_ancestor_joint_idxs]
    ).get_matrix()
    return Pose.create_from_pq(
        mat[:, :3, 3], rotation_conversions.matrix_to_quaternion(mat[:, :3, :3])
    )


def solve(kinematics, target, qpos, current_pose=None, **solver_config):
    config = dict(type="levenberg_marquardt", alpha=1.0, **solver_config)
    result = qpos.clone()
    controlled = kinematics.active_ancestor_joint_idxs[kinematics.qmask]
    result[:, controlled] = kinematics.compute_ik(
        target, qpos, current_pose=current_pose, solver_config=config
    )
    return result


def reachable_targets(kinematics, qpos, num_targets):
    torch.manual_seed(0)
    goal = qpos.repeat(num_targets, 1)
    controlled = kinematics.active_ancestor_joint_idxs[kinematics.qmask]
    goal[:, controlled] += 0.15 * (torch.rand(num_targets, len(controlled)) - 0.5)
    return ee_pose(kinematics, goal)


def test_one_iteration_matches_the_default(gpu_ik_on_cpu):
    kinematics, qpos = gpu_ik_on_cpu
    target = reachable_targets(kinematics, qpos, 1)
    assert torch.equal(
        solve(kinematics, target, qpos),
        solve(kinematics, target, qpos, solver_iterations=1),
    )


def test_more_iterations_reach_the_target(gpu_ik_on_cpu):
    kinematics, qpos = gpu_ik_on_cpu
    target = reachable_targets(kinematics, qpos, 16)
    qpos = qpos.repeat(16, 1)
    errors = [
        (
            ee_pose(kinematics, solve(kinematics, target, qpos, solver_iterations=n)).p
            - target.p
        )
        .norm(dim=-1)
        .max()
        for n in (1, 2, 4)
    ]
    assert errors[0] > 1e-3 and errors[1] < errors[0] and errors[2] < 1e-5


def test_current_pose_in_another_frame(gpu_ik_on_cpu):
    kinematics, qpos = gpu_ik_on_cpu
    target = reachable_targets(kinematics, qpos, 1)
    offset = Pose.create_from_pq(torch.tensor([[0.3, -0.2, 0.5]]))
    result = solve(
        kinematics,
        offset * target,
        qpos,
        current_pose=offset * ee_pose(kinematics, qpos),
        solver_iterations=4,
    )
    assert (ee_pose(kinematics, result).p - target.p).norm() < 1e-5


def test_delta_pose_needs_one_iteration(gpu_ik_on_cpu):
    kinematics, qpos = gpu_ik_on_cpu
    with pytest.raises(AssertionError):
        kinematics.compute_ik(
            torch.zeros(1, 6),
            qpos,
            is_delta_pose=True,
            solver_config=dict(
                type="levenberg_marquardt", alpha=1.0, solver_iterations=2
            ),
        )
