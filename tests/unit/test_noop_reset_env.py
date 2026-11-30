"""
Unit tests for agent.NoopResetEnv (issue #29 review follow-up), the OpenAI-Baselines-style
wrapper that performs a randomized no-op warmup inside reset() itself, so gymnasium's
NEXT_STEP auto-reset re-randomizes every episode's start during training, not just the
first.
"""
import gymnasium as gym
import numpy as np

from src.utils.space_invaders import NoopResetEnv


class ScriptedEnv(gym.Env):
    """Emits obs = step count since the last reset(); terminates after `episode_length` steps."""

    def __init__(self, episode_length=1000):
        self.episode_length = episode_length
        self.observation_space = gym.spaces.Box(0, 10 ** 6, shape=(1,), dtype=int)
        self.action_space = gym.spaces.Discrete(2)
        self.reset_count = 0
        self.t = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.reset_count += 1
        self.t = 0
        return [self.t], {"reset_count": self.reset_count}

    def step(self, action):
        self.t += 1
        return [self.t], 0.0, self.t >= self.episode_length, False, {"reset_count": self.reset_count}


def test_reset_uses_the_environment_rng_and_advances_it_between_episodes():
    env = NoopResetEnv(ScriptedEnv())
    expected = np.random.default_rng(42).integers(4, 31, size=2)
    first_obs, _ = env.reset(seed=42)
    second_obs, _ = env.reset()

    assert [first_obs[0], second_obs[0]] == expected.tolist()


def test_reset_recovers_from_termination_during_the_noop_warmup():
    # episode_length=3 means the no-op warmup itself terminates the episode partway
    # through its no-op steps; reset() must re-reset and keep going rather than crash.
    env = NoopResetEnv(ScriptedEnv(episode_length=3))
    obs, info = env.reset()

    # a step that terminates always has its obs overwritten by the following reset's,
    # so the returned obs can never be the terminal step count itself.
    assert obs[0] < 3
    assert info["reset_count"] > 1


def test_noop_action_is_used_for_the_warmup_steps():
    seen_actions = []

    class RecordingEnv(ScriptedEnv):
        def step(self, action):
            seen_actions.append(action)
            return super().step(action)

    env = NoopResetEnv(RecordingEnv(), noop_action=0)
    env.reset()

    assert set(seen_actions) == {0}
