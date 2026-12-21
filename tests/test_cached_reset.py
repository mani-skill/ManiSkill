import gymnasium as gym
import numpy as np
import torch

from mani_skill.utils.wrappers.cached_reset import CachedResetWrapper


class _FakeBaseEnv(gym.Env):
    """Batched stand-in for a ManiSkill env whose state is the index of the reset."""

    def __init__(self, num_envs):
        self.num_envs = num_envs
        self.device = torch.device("cpu")
        self._state = torch.zeros(num_envs)
        self._next_value = 0.0
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (1,))
        self.action_space = gym.spaces.Box(-1, 1, (1,))

    @property
    def unwrapped(self):
        return self

    def get_state_dict(self):
        return dict(value=self._state.clone())

    def reset(self, *, seed=None, options=None):
        options = options or {}
        if "reset_to_env_states" in options:
            self._state = options["reset_to_env_states"]["env_states"]["value"].clone()
        else:
            n = len(options["env_idx"])
            self._state = torch.arange(self._next_value, self._next_value + self.num_envs)
            self._next_value += n
        return self._state.clone(), {}


def test_cached_resets_count_matches_cache_when_final_batch_is_partial():
    env = CachedResetWrapper(
        _FakeBaseEnv(num_envs=4), config=dict(num_resets=5, device="cpu")
    )
    cached = env._cached_resets_env_states["value"]
    assert cached.shape[0] == 5
    assert env._num_cached_resets == 5

    torch.manual_seed(0)
    for _ in range(200):
        env.reset()
        assert env.unwrapped._state.max() < 5
