import numpy as np

from mani_skill.utils.gym_utils import extract_scalars_from_info


def test_extract_scalars_from_info_single_env():
    info = {
        "success": np.array([True]),
        "elapsed_steps": np.array([3]),
        "tcp_to_obj_dist": np.array([0.25], dtype=np.float32),
        "is_grasped": False,
        "name": "PickCube-v1",
    }
    result = extract_scalars_from_info(info, batch_size=1)
    assert result == {
        "success": 1.0,
        "elapsed_steps": 3.0,
        "tcp_to_obj_dist": 0.25,
        "is_grasped": 0.0,
    }


def test_extract_scalars_from_info_batched():
    info = {
        "success": np.array([True, False]),
        "elapsed_steps": np.array([3, 4]),
    }
    result = extract_scalars_from_info(info, batch_size=2)
    assert result == {
        "success": [1.0, 0.0],
        "elapsed_steps": [3.0, 4.0],
    }
