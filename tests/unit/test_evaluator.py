from unittest.mock import Mock

import numpy as np
import pytest
import torch
from PIL import Image

from src.agent.evaluator import Evaluator
from src.models.cnn import CNNModelPY
from src.utils.checkpoint_store import CheckpointStore


class TwoGames:
    action_space = type('Actions', (), {'n': 3})()

    def __init__(self):
        self.episode = 0
        self.closed = False

    def reset(self):
        self.episode += 1
        self.steps = 0
        return self.frame(), {}

    def frame(self):
        return np.full((210, 160, 3), self.steps, dtype=np.uint8)

    def step(self, action):
        assert action == 2
        self.steps += 1
        assert self.steps <= 5, 'evaluator stepped past the episode boundary'
        done = self.steps == 5
        return self.frame(), 2.0, done and self.episode == 1, done and self.episode == 2, {'lives': 1}

    def close(self):
        self.closed = True


def test_evaluates_published_main_weights_in_one_env(tmp_path, monkeypatch):
    model = CNNModelPY(3, device=torch.device('cpu'))
    with torch.no_grad():
        model.fc2.weight.zero_()
        model.fc2.bias.copy_(torch.tensor([0., 0., 1.]))
    CheckpointStore(tmp_path).publish({'num_envs': 4}, lambda gen: model.save_model(str(gen / 'model')))

    env = TwoGames()
    factory = Mock(return_value=env)
    monkeypatch.setattr('src.agent.evaluator.make_space_invaders_env', factory)
    for cls in ('src.models.cnn.Adam', 'src.models.cnn.RMSprop', 'src.utils.replay_memory.VectorizedReplayMemory',
                'gymnasium.vector.SyncVectorEnv', 'gymnasium.vector.AsyncVectorEnv'):
        monkeypatch.setattr(f'{cls}.__init__', Mock(side_effect=AssertionError(f'unexpected {cls}')))

    assert Evaluator(tmp_path).evaluate(2, tmp_path) == [10., 10.]

    factory.assert_called_once_with()
    assert env.closed
    for episode in (1, 2):
        with Image.open(tmp_path / f'eval_{episode}_10.0.gif') as gif:
            assert gif.n_frames == 2  # five raw frames, held action repeated up to four times
            assert gif.size == (320, 420)


def test_closes_env_if_checkpoint_load_fails(tmp_path, monkeypatch):
    env = TwoGames()
    monkeypatch.setattr('src.agent.evaluator.make_space_invaders_env', lambda: env)
    with pytest.raises(FileNotFoundError, match='current.json'):
        Evaluator(tmp_path).evaluate(1)
    assert env.closed
