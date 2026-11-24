import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from src.utils.checkpoint_store import CheckpointStore


def _components(path):
    (path / "model").mkdir()
    (path / "model" / "model.pth").write_bytes(b"model")
    (path / "history").mkdir()
    (path / "history" / "train_history_1").write_bytes(b"history")


def _replay(path):
    path.mkdir()
    (path / "env_0").mkdir()
    (path / "env_0" / "replay_memory.npz").write_bytes(b"replay")


def test_generations_reuse_replay_without_copying_it(tmp_path):
    store = CheckpointStore(tmp_path)
    store.publish({"num_envs": 1}, _components, _replay)
    first_generation, first_manifest = store.current()
    replay_id = first_manifest["replay_snapshot"]

    store.publish({"num_envs": 1}, _components)
    second_generation, second_manifest = store.current()

    assert second_generation != first_generation
    assert not first_generation.exists()
    assert second_manifest["replay_snapshot"] == replay_id
    assert [p.name for p in store.replays.iterdir()] == [replay_id]
    assert (store.replays / replay_id / "env_0" / "replay_memory.npz").read_bytes() == b"replay"

    store.publish({"num_envs": 1}, _components, _replay)
    third_generation, third_manifest = store.current()
    assert third_generation != second_generation
    assert not (store.replays / replay_id).exists()
    assert [p.name for p in store.replays.iterdir()] == [third_manifest["replay_snapshot"]]


def test_first_generation_can_explicitly_omit_replay_and_repeated_saves_get_unique_ids(tmp_path):
    store = CheckpointStore(tmp_path)
    store.publish({"num_envs": 1}, _components)
    first_generation, manifest = store.current()
    assert manifest["replay_snapshot"] is None

    store.publish({"num_envs": 1}, _components)
    second_generation, manifest = store.current()
    assert manifest["replay_snapshot"] is None
    assert second_generation != first_generation
    assert not first_generation.exists()


@pytest.mark.parametrize("failure", ["replay", "model", "history", "manifest", "pointer"])
def test_interrupted_save_keeps_previous_generation_loadable(tmp_path, monkeypatch, failure):
    store = CheckpointStore(tmp_path)
    store.publish({"num_envs": 1}, _components, _replay)
    original_generation, original_manifest = store.current()
    original_pointer = store.pointer.read_bytes()

    def fail_component(path):
        path.mkdir()
        raise RuntimeError("interrupted replay write")

    def fail_model(path):
        (path / "model").mkdir()
        raise RuntimeError("interrupted model write")

    def fail_history(path):
        (path / "model").mkdir()
        (path / "history").mkdir()
        raise RuntimeError("interrupted history write")

    if failure == "pointer":
        real_replace = os.replace

        def fail_replace(src, dst):
            if Path(dst) == store.pointer:
                raise RuntimeError("interrupted publication")
            return real_replace(src, dst)

        monkeypatch.setattr("src.utils.checkpoint_store.os.replace", fail_replace)
    if failure == "manifest":
        real_dump = json.dump

        def fail_manifest(obj, file):
            if Path(file.name).name == "manifest.json":
                raise RuntimeError("interrupted manifest write")
            return real_dump(obj, file)

        monkeypatch.setattr("src.utils.checkpoint_store.json.dump", fail_manifest)

    with pytest.raises(RuntimeError, match="interrupted"):
        store.publish(
            {"num_envs": 1},
            fail_model if failure == "model" else fail_history if failure == "history" else _components,
            fail_component if failure == "replay" else _replay,
        )

    assert store.pointer.read_bytes() == original_pointer
    assert store.current() == (original_generation, original_manifest)
    assert (original_generation / "model" / "model.pth").read_bytes() == b"model"
    assert (store.replays / original_manifest["replay_snapshot"] / "env_0" / "replay_memory.npz").exists()
    assert len(list(store.replays.iterdir())) == 2
    assert len(list(store.generations.iterdir())) == (1 if failure == "replay" else 2)

    monkeypatch.undo()
    store.publish({"num_envs": 1}, _components)
    generation, manifest = store.current()
    assert generation != original_generation
    assert manifest["replay_snapshot"] == original_manifest["replay_snapshot"]
    assert list(store.generations.iterdir()) == [generation]
    assert list(store.replays.iterdir()) == [store.replays / manifest["replay_snapshot"]]


def test_failed_cleanup_does_not_invalidate_newly_published_generation(tmp_path, monkeypatch):
    store = CheckpointStore(tmp_path)
    store.publish({"num_envs": 1}, _components, _replay)
    old_generation, old_manifest = store.current()

    with patch.object(store, "cleanup", side_effect=RuntimeError("interrupted cleanup")):
        with pytest.raises(RuntimeError, match="interrupted cleanup"):
            store.publish({"num_envs": 1}, _components, _replay)

    new_generation, new_manifest = store.current()
    assert new_generation != old_generation
    assert new_manifest["replay_snapshot"] != old_manifest["replay_snapshot"]
    assert (new_generation / "model" / "model.pth").exists()
    assert (store.replays / new_manifest["replay_snapshot"]).exists()
    assert old_generation.exists()

    store.publish({"num_envs": 1}, _components)
    assert len(list(store.generations.iterdir())) == 1
    assert [p.name for p in store.replays.iterdir()] == [new_manifest["replay_snapshot"]]


def test_missing_referenced_replay_cannot_be_silently_republished(tmp_path):
    store = CheckpointStore(tmp_path)
    store.publish({"num_envs": 1}, _components, _replay)
    generation, manifest = store.current()
    (store.replays / manifest["replay_snapshot"]).rename(tmp_path / "removed-replay")

    with pytest.raises(FileNotFoundError, match="Replay snapshot is missing shard"):
        store.publish({"num_envs": 1}, _components)

    assert store.current() == (generation, manifest)


def test_incomplete_new_replay_cannot_be_published(tmp_path):
    store = CheckpointStore(tmp_path)
    store.publish({"num_envs": 1}, _components, _replay)
    previous = store.current()

    with pytest.raises(FileNotFoundError, match="Replay snapshot is missing shard"):
        store.publish({"num_envs": 1}, _components, lambda path: path.mkdir())

    assert store.current() == previous
    assert len(list(store.replays.iterdir())) == 2
    store.publish({"num_envs": 1}, _components)
    assert len(list(store.replays.iterdir())) == 1


def test_replay_cannot_be_reused_with_different_environment_count(tmp_path):
    store = CheckpointStore(tmp_path)
    store.publish({"num_envs": 1}, _components, _replay)
    previous = store.current()

    with pytest.raises(ValueError, match="different num_envs"):
        store.publish({"num_envs": 2}, _components)

    assert store.current() == previous


def test_cleanup_preserves_unmanaged_data(tmp_path):
    store = CheckpointStore(tmp_path)
    store.publish({"num_envs": 1}, _components)
    (store.generations / "notes").mkdir()
    (store.replays / "user-data").mkdir()

    store.publish({"num_envs": 1}, _components)

    assert (store.generations / "notes").exists()
    assert (store.replays / "user-data").exists()
