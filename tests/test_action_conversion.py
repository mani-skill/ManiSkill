from math import pi
from types import SimpleNamespace

import numpy as np
import pytest
import sapien
import torch

from mani_skill.agents.controllers import PDEEPoseController
from mani_skill.trajectory.utils.actions.conversion import (
    delta_pose_to_pd_ee_delta,
    euler_xyz_from_quaternion,
    inverse_delta_to_pd_ee_euler,
)
from mani_skill.utils.geometry import rotation_conversions


@pytest.mark.parametrize(
    "expected_euler",
    [
        [0.31, -0.27, 0.42],
        [0.50, 0.50, 0.50],
        [-0.40, 0.20, 0.35],
        [0.00, 0.60, -0.45],
    ],
)
def test_quaternion_conversion_matches_pd_ee_xyz_euler_contract(expected_euler):
    expected_euler = torch.tensor(expected_euler)
    quaternion = rotation_conversions.matrix_to_quaternion(
        rotation_conversions.euler_angles_to_matrix(expected_euler, "XYZ")
    )

    actual_euler = euler_xyz_from_quaternion(quaternion.numpy())
    actual_matrix = rotation_conversions.euler_angles_to_matrix(
        torch.from_numpy(actual_euler), "XYZ"
    )
    expected_matrix = rotation_conversions.euler_angles_to_matrix(expected_euler, "XYZ")

    torch.testing.assert_close(actual_matrix, expected_matrix, atol=1e-6, rtol=1e-6)


def test_quaternion_conversion_round_trips_seeded_xyz_rotation_batch():
    generator = torch.Generator().manual_seed(1495)
    expected_euler = (
        torch.rand((128, 3), generator=generator, dtype=torch.float64) * 2.4 - 1.2
    )
    expected_matrices = rotation_conversions.euler_angles_to_matrix(
        expected_euler, "XYZ"
    )
    quaternions = rotation_conversions.matrix_to_quaternion(expected_matrices)

    actual_euler = euler_xyz_from_quaternion(quaternions.numpy())
    actual_matrices = rotation_conversions.euler_angles_to_matrix(
        torch.from_numpy(actual_euler), "XYZ"
    )

    torch.testing.assert_close(actual_matrices, expected_matrices, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize(
    "expected_euler",
    [
        [0.31, -0.27, 0.42],
        [0.50, 0.50, 0.50],
        [-0.40, 0.20, 0.35],
        [0.00, 0.60, -0.45],
    ],
)
def test_delta_pose_conversion_reconstructs_target_with_legacy_controller_scale(
    expected_euler,
):
    expected_euler = torch.tensor(expected_euler)
    quaternion = rotation_conversions.matrix_to_quaternion(
        rotation_conversions.euler_angles_to_matrix(expected_euler, "XYZ")
    )
    controller = object.__new__(PDEEPoseController)
    controller.config = SimpleNamespace(
        use_delta=True, normalize_action=True, rot_lower=-2 * pi, rot_upper=2 * pi
    )
    controller.action_space_low = torch.tensor([-0.1] * 3 + [-2 * pi] * 3)
    controller.action_space_high = torch.tensor([0.1] * 3 + [2 * pi] * 3)
    inverse_delta = rotation_conversions.quaternion_invert(quaternion)
    delta_pose = sapien.Pose(np.array([0.01, -0.02, 0.03]), inverse_delta.numpy())

    action = delta_pose_to_pd_ee_delta(controller, delta_pose)

    mapped_action = controller._clip_and_scale_action(
        torch.as_tensor(action, dtype=torch.float32)[None]
    )[0]
    np.testing.assert_allclose(
        mapped_action[:3].numpy(), [0.01, -0.02, 0.03], atol=1e-6
    )
    actual_rotation = rotation_conversions.euler_angles_to_matrix(
        mapped_action[3:], "XYZ"
    )
    expected_rotation = rotation_conversions.euler_angles_to_matrix(
        expected_euler, "XYZ"
    )
    torch.testing.assert_close(actual_rotation, expected_rotation, atol=1e-6, rtol=1e-6)


def test_delta_pose_conversion_tracks_positive_rot_upper_controller_scale():
    expected_euler = torch.tensor([0.31, -0.27, 0.42])
    quaternion = rotation_conversions.matrix_to_quaternion(
        rotation_conversions.euler_angles_to_matrix(expected_euler, "XYZ")
    )
    controller = object.__new__(PDEEPoseController)
    controller.config = SimpleNamespace(
        use_delta=True, normalize_action=True, rot_lower=-2 * pi, rot_upper=2 * pi
    )
    controller.action_space_low = torch.tensor([-0.1] * 3 + [-2 * pi] * 3)
    controller.action_space_high = torch.tensor([0.1] * 3 + [2 * pi] * 3)
    # Model #1472's positive rot_upper mapping; the production converter probes
    # the active mapper instead of assuming which config field it uses.
    controller._clip_and_scale_action = lambda action: torch.cat(
        [action[:, :3], action[:, 3:] * (2 * pi)], dim=1
    )
    inverse_delta = rotation_conversions.quaternion_invert(quaternion)
    delta_pose = sapien.Pose(np.array([0.01, -0.02, 0.03]), inverse_delta.numpy())

    action = delta_pose_to_pd_ee_delta(controller, delta_pose)
    mapped_rotation = controller._clip_and_scale_action(
        torch.as_tensor(action, dtype=torch.float32)[None]
    )[0, 3:]
    actual_rotation = rotation_conversions.euler_angles_to_matrix(
        mapped_rotation, "XYZ"
    )
    expected_rotation = rotation_conversions.euler_angles_to_matrix(
        expected_euler, "XYZ"
    )
    torch.testing.assert_close(actual_rotation, expected_rotation, atol=1e-6, rtol=1e-6)


def test_delta_pose_conversion_tracks_anisotropic_rotation_scales():
    expected_euler = torch.tensor([0.03, -0.02, 0.04])
    quaternion = rotation_conversions.matrix_to_quaternion(
        rotation_conversions.euler_angles_to_matrix(expected_euler, "XYZ")
    )
    scales = torch.tensor([-2 * pi, -pi, -1.5 * pi])
    controller = object.__new__(PDEEPoseController)
    controller.config = SimpleNamespace(
        use_delta=True,
        normalize_action=True,
        rot_lower=scales,
        rot_upper=-scales,
    )
    controller.action_space_low = torch.tensor([-0.1] * 3 + [-1.0] * 3)
    controller.action_space_high = torch.tensor([0.1] * 3 + [1.0] * 3)
    inverse_delta = rotation_conversions.quaternion_invert(quaternion)
    delta_pose = sapien.Pose(np.zeros(3), inverse_delta.numpy())

    action = delta_pose_to_pd_ee_delta(controller, delta_pose)
    mapped_rotation = controller._clip_and_scale_action(
        torch.as_tensor(action, dtype=torch.float32)[None]
    )[0, 3:]
    actual_rotation = rotation_conversions.euler_angles_to_matrix(
        mapped_rotation, "XYZ"
    )
    expected_rotation = rotation_conversions.euler_angles_to_matrix(
        expected_euler, "XYZ"
    )
    torch.testing.assert_close(actual_rotation, expected_rotation, atol=1e-6, rtol=1e-6)


def test_delta_pose_conversion_rejects_unrepresentable_rotation_norm():
    # The live controller renormalizes actions with ||rotation|| > 1.
    # Without this guard a converted trajectory silently replays a smaller
    # rotation, even though each Euler component is within the axis bounds.
    expected_euler = torch.tensor([0.31, -0.27, 0.42])
    quaternion = rotation_conversions.matrix_to_quaternion(
        rotation_conversions.euler_angles_to_matrix(expected_euler, "XYZ")
    )
    controller = object.__new__(PDEEPoseController)
    controller.config = SimpleNamespace(
        use_delta=True, normalize_action=True, rot_lower=-0.5, rot_upper=0.5
    )
    controller.action_space_low = torch.tensor([-0.1] * 3 + [-0.5] * 3)
    controller.action_space_high = torch.tensor([0.1] * 3 + [0.5] * 3)
    inverse_delta = rotation_conversions.quaternion_invert(quaternion)
    delta_pose = sapien.Pose(np.zeros(3), inverse_delta.numpy())

    # All coordinates lie within [-1, 1], but their Euclidean norm is > 1.
    candidate = expected_euler.numpy() / -0.5
    assert np.all(np.abs(candidate) <= 1)
    assert np.linalg.norm(candidate) > 1
    with pytest.raises(ValueError, match="unit-norm action limit"):
        delta_pose_to_pd_ee_delta(controller, delta_pose)


@pytest.mark.parametrize(
    ("scales", "message"),
    [
        ([2 * pi, 0.0, 2 * pi], "zero or non-finite scale"),
        ([2 * pi, 2 * pi, 2 * pi], "axis-separable"),
    ],
)
def test_delta_pose_conversion_rejects_unsupported_rotation_mappings(scales, message):
    controller = object.__new__(PDEEPoseController)
    controller.config = SimpleNamespace(
        use_delta=True, normalize_action=True, rot_lower=-2 * pi, rot_upper=2 * pi
    )
    controller.action_space_low = torch.tensor([-0.1] * 3 + [-1.0] * 3)
    controller.action_space_high = torch.tensor([0.1] * 3 + [1.0] * 3)
    mapping = torch.diag(torch.tensor(scales, dtype=torch.float32))
    if message == "axis-separable":
        mapping[0, 1] = 0.25
    controller._clip_and_scale_action = lambda action: torch.cat(
        [action[:, :3], action[:, 3:] @ mapping.T], dim=1
    )
    delta_pose = sapien.Pose()

    with pytest.raises(ValueError, match=message):
        delta_pose_to_pd_ee_delta(controller, delta_pose)


@pytest.mark.parametrize("batch_shape", [(4,), (2, 3)])
def test_normalized_rotation_conversion_checks_each_action(batch_shape):
    scale = np.array([-0.8, 1.2, 0.6])
    expected_action = np.broadcast_to(
        np.array([0.6, -0.2, 0.1]), (*batch_shape, 3)
    ).copy()
    # Each row is feasible, even though the norm of the whole batch exceeds 1.
    assert np.linalg.norm(expected_action) > 1
    assert np.all(np.linalg.norm(expected_action, axis=-1) < 1)

    def inverse_quaternion(action):
        matrix = rotation_conversions.euler_angles_to_matrix(
            torch.from_numpy(action * scale), "XYZ"
        )
        return rotation_conversions.quaternion_invert(
            rotation_conversions.matrix_to_quaternion(matrix)
        ).numpy()

    actual = inverse_delta_to_pd_ee_euler(
        inverse_quaternion(expected_action), scale
    )
    np.testing.assert_allclose(actual, expected_action, atol=1e-6, rtol=1e-6)

    # One infeasible row must still reject the batch.
    expected_action.reshape(-1, 3)[0] = [1.1, 0, 0]
    with pytest.raises(ValueError, match="unit-norm action limit"):
        inverse_delta_to_pd_ee_euler(inverse_quaternion(expected_action), scale)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_trajectory_replay_can_clip_and_retry_large_rotation(axis):
    controller = object.__new__(PDEEPoseController)
    controller.config = SimpleNamespace(
        use_delta=True, normalize_action=True, rot_lower=-0.2, rot_upper=0.2
    )
    controller.action_space_low = torch.tensor([-0.1] * 3 + [-0.2] * 3)
    controller.action_space_high = torch.tensor([0.1] * 3 + [0.2] * 3)
    target = torch.zeros(3)
    target[axis] = 0.5
    residual = target.clone()
    # Single-axis rotations commute, so subtracting the executed Euler angle
    # is an exact residual update in this test's idealized plant.
    for step in range(3):
        q = rotation_conversions.matrix_to_quaternion(
            rotation_conversions.euler_angles_to_matrix(residual, "XYZ")
        )
        inverse_q = rotation_conversions.quaternion_invert(q)
        pose = sapien.Pose(np.zeros(3), inverse_q.numpy())
        if step < 2:
            with pytest.raises(ValueError, match="unit-norm action limit"):
                delta_pose_to_pd_ee_delta(controller, pose)
        action = delta_pose_to_pd_ee_delta(
            controller, pose, allow_rotation_clipping=True
        )
        norm = np.linalg.norm(action[3:])
        assert (norm > 1) == (step < 2)
        action[3:] /= max(1.0, norm)
        mapped = controller._clip_and_scale_action(
            torch.as_tensor(action, dtype=torch.float32)[None]
        )[0, 3:]
        residual = residual - mapped
    torch.testing.assert_close(residual, torch.zeros(3), atol=1e-6, rtol=0)


@pytest.mark.parametrize("allow_clipping", [False, True])
def test_invalid_quaternion_rejected_even_with_clipping(allow_clipping):
    with pytest.raises(ValueError, match="non-finite normalized rotation action"):
        inverse_delta_to_pd_ee_euler(
            np.zeros(4), 0.2, allow_clipping=allow_clipping
        )
