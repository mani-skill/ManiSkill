import numpy as np
import pytest

pytest.importorskip("stable_baselines3")

from mani_skill.vector.wrappers.sb3 import select_index_from_dict  # noqa: E402


def test_selected_observation_does_not_alias_the_batch():
    batch = np.array([[7.0], [11.0]])
    selected = select_index_from_dict(batch, 0)
    batch[0] = 0.0
    assert selected.tolist() == [7.0]

    nested = dict(state=np.array([[1.0], [2.0]]))
    selected = select_index_from_dict(nested, 1)
    nested["state"][1] = 0.0
    assert selected["state"].tolist() == [2.0]
