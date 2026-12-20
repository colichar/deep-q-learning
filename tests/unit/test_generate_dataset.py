from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from src.utils import evaluation_dataset


def test_generate_evaluation_dataset(tmp_path, monkeypatch):
    def frame(value):
        return np.full((210, 160, 3), value, dtype=np.uint8)

    def collect(path):
        env = Mock(spec=["reset", "step", "close", "spec", "action_space"])
        env.spec = SimpleNamespace(id="TestEnv-v0")
        env.action_space = SimpleNamespace(n=6)
        env.reset.side_effect = [(frame(i), {"lives": 3}) for i in (0, 40, 60)]
        env.step.side_effect = [
            (frame(10), 0, False, False, {"lives": 2}),
            (frame(20), 0, False, False, {"lives": 2}),
            (frame(30), 0, True, False, {"lives": 0}),
            (frame(50), 0, False, True, {"lives": 3}),
        ]
        monkeypatch.setattr(evaluation_dataset, "make_space_invaders_training_env", lambda: env)
        evaluation_dataset.generate_evaluation_dataset(7, path, seed=17)
        env.close.assert_called_once()
        assert [call.kwargs.get("seed") for call in env.reset.call_args_list] == [17, None, None]
        actions = [call.args[0] for call in env.step.call_args_list]
        assert all(0 <= action < env.action_space.n for action in actions)
        return actions

    actions = collect(tmp_path / "first")
    assert collect(tmp_path / "second") == actions
    archive, = (tmp_path / "first").glob("*.npz")
    with np.load(archive, allow_pickle=False) as data:
        assert archive.stem == f"eval_dataset_{data['dataset_id'].item()}"
        assert data["env_id"].item() == "TestEnv-v0"
        assert data["seed"].item() == 17
        assert data["policy"].item() == "uniform_random"
        assert data["frame_count"].item() == 7
        frames = data["frames"]
        assert frames.shape == (7, 84, 84)
        assert frames.dtype == np.uint8
        assert np.all(np.diff(frames[:, 0, 0].astype(int)) > 0)
        assert data["boundary"].dtype == np.bool_
        np.testing.assert_array_equal(data["boundary"], [False, True, False, True, False, True, False])


@pytest.mark.parametrize(("length", "flagged", "starts"), [
    (3, [], []),
    (4, [], [0]),
    (7, [], [0, 1, 2, 3]),
    (10, [4], [0, 5, 6]),
    (4, [3], []),
])
def test_load_evaluation_dataset(tmp_path, length, flagged, starts):
    frames = np.broadcast_to(np.arange(length, dtype=np.uint8)[:, None, None], (length, 84, 84))
    boundary = np.zeros(length, dtype=bool)
    boundary[flagged] = True
    path = tmp_path / "states.npz"
    np.savez(path, frames=frames, boundary=boundary)

    states = list(evaluation_dataset.load_evaluation_dataset(path))
    assert len(states) == len(starts)
    for state, start in zip(states, starts):
        assert isinstance(state, torch.Tensor)
        assert state.dtype == torch.uint8
        np.testing.assert_array_equal(state.numpy(), frames[start:start + 4])
