import json
import os

import pytest
import torch

from src.agent.evaluator import load_main_network
from src.models.cnn import CNNModelPY
from src.utils.checkpoint_store import CheckpointStore
from src.utils.weights_store import WeightsStore


def test_only_strict_improvements_publish_a_new_pair(tmp_path):
    store = WeightsStore(tmp_path)
    assert store.best_metadata() is None
    assert store.record_best({"bias": torch.tensor([1.])}, -3, 0)
    assert store.best_metadata() == {
        "evaluation_score": -3, "completed_transitions": 0, "metric": "mean_raw_full_game_score",
    }
    before = {p.name: p.read_bytes() for p in store.best.iterdir()}
    assert set(before) == {"model.pth", "metadata.json"}
    for score in (-4, -3):
        assert not store.record_best({}, score, 10)
        assert {p.name: p.read_bytes() for p in store.best.iterdir()} == before

    assert store.record_best({"bias": torch.tensor([2.])}, 1.5, 20)
    assert store.best_metadata()["evaluation_score"] == 1.5
    assert store.best_metadata()["completed_transitions"] == 20
    assert torch.load(store.best / "model.pth", weights_only=True)["bias"].item() == 2


@pytest.mark.parametrize("score", [float("nan"), float("inf"), float("-inf")])
def test_invalid_score_never_creates_weights(tmp_path, score):
    store = WeightsStore(tmp_path)
    with pytest.raises(ValueError, match="evaluation_score"):
        store.record_best({}, score, 0)
    assert not store.path.exists()


@pytest.mark.parametrize("count", [-1, 1.5, True])
def test_invalid_counts(tmp_path, count):
    store = WeightsStore(tmp_path)
    with pytest.raises(ValueError, match="completed_transitions"):
        store.record_best({}, 1, count)
    with pytest.raises(ValueError, match="completed_transitions"):
        store.save_snapshot({}, count)


def test_interrupted_best_publish_keeps_old_pair(tmp_path, monkeypatch):
    store = WeightsStore(tmp_path)
    store.record_best({"x": torch.tensor(1)}, 1, 10)
    replace = os.replace

    def fail_publish(src, dst):
        if dst == store.best:
            raise OSError("interrupted")
        replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_publish)
    with pytest.raises(OSError, match="interrupted"):
        store.record_best({"x": torch.tensor(2)}, 2, 20)
    assert store.best_metadata()["evaluation_score"] == 1
    assert torch.load(store.best / "model.pth", weights_only=True)["x"].item() == 1


def test_interrupted_snapshot_preserves_existing_file(tmp_path, monkeypatch):
    store = WeightsStore(tmp_path)
    path = store.save_snapshot({"x": torch.tensor(1)}, 8)
    before = path.read_bytes()

    def interrupt(state, staged):
        staged.write_bytes(b"partial")
        raise OSError("interrupted")

    monkeypatch.setattr(torch, "save", interrupt)
    with pytest.raises(OSError, match="interrupted"):
        store.save_snapshot({}, 8)
    assert path.read_bytes() == before
    assert list(store.snapshots.iterdir()) == [path]


def test_checkpoint_cleanup_and_weight_publication_are_independent(tmp_path):
    checkpoints = CheckpointStore(tmp_path)
    checkpoints.publish({"num_envs": 1}, lambda generation: None)
    pointer = checkpoints.pointer.read_bytes()
    generation, manifest = checkpoints.current()
    store = WeightsStore(tmp_path)
    store.record_best({}, 8, 1)
    later = store.save_snapshot({}, 12)
    earlier = store.save_snapshot({}, 3)
    assert checkpoints.pointer.read_bytes() == pointer
    assert checkpoints.current() == (generation, manifest)
    checkpoints.publish({"num_envs": 1}, lambda generation: None)
    assert not generation.exists()
    assert store.list_snapshots() == [earlier, later]
    assert (store.best / "model.pth").is_file()
    assert json.loads((store.best / "metadata.json").read_text())["evaluation_score"] == 8


def test_evaluator_loads_only_main_weights(tmp_path):
    model = CNNModelPY(3, device=torch.device("cpu"))
    store = WeightsStore(tmp_path)
    store.record_best(model.state_dict(), 19, 32)
    snapshot = store.save_snapshot(model.state_dict(), 32)
    for path in (snapshot, store.best / "model.pth"):
        weights = torch.load(path, weights_only=True)
        assert weights.keys() == model.state_dict().keys()
        assert "optimizer_state_dict" not in weights
    for path in (store.best, store.best / "model.pth", snapshot):
        loaded = load_main_network(path)
        assert not loaded.training and loaded.optimizer is None
        for name, weight in loaded.state_dict().items():
            assert torch.equal(weight.cpu(), model.state_dict()[name])
    assert not (tmp_path / "current.json").exists()


def test_interrupted_swap_is_readable_and_branchable_without_modifying_source(tmp_path):
    store = WeightsStore(tmp_path / "source")
    model = CNNModelPY(3, device=torch.device("cpu"), optimizer=None)
    store.record_best(model.state_dict(), 42, 10)
    store.best.rename(store.path / ".previous-best")

    loaded = load_main_network(store.best)
    assert torch.equal(loaded.fc2.weight.cpu(), model.fc2.weight)
    branch = WeightsStore(tmp_path / "branch")
    store.copy_best_to(branch)
    assert not store.best.exists()
    assert branch.best_metadata() == store.best_metadata()
    assert (branch.best / "model.pth").is_file()
    assert not store.record_best(model.state_dict(), 40, 12)
    assert store.record_best(model.state_dict(), 43, 14)
    assert store.best_metadata()["evaluation_score"] == 43
    assert branch.best_metadata()["evaluation_score"] == 42
