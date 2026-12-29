"""Checkpoint round-trip tests without ALE environments."""
import csv
import pickle
import random
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from src.agent.agent import SpaceInvaderAgent
from src.models.cnn import CNNModelPY
from src.utils.checkpoint_store import CheckpointStore
from src.utils.replay_memory import VectorizedReplayMemory
from src.utils.training_config import TrainingConfig
from src.utils.weights_store import WeightsStore


def _agent(num_envs, optimizer="adam"):
    agent = SpaceInvaderAgent.__new__(SpaceInvaderAgent)
    agent.num_envs = num_envs
    agent.config = TrainingConfig(num_envs=num_envs, optimizer=optimizer, memory_size=16 * num_envs, batch_size=4)
    agent.checkpoint_path = None
    agent.MainModel = CNNModelPY(n_actions=6, device=torch.device("cpu"), optimizer=optimizer)
    agent.TargetModel = CNNModelPY(n_actions=6, device=torch.device("cpu"))
    # Equal sub-buffer capacities reproduce the partial-load bug rather than a shape error.
    agent.ReplayMemory = VectorizedReplayMemory(num_envs, capacity=16 * num_envs, batch_size=4)
    agent.transition_nums = []
    agent.averaged_losses = []
    agent.losses = []
    agent.rewards = []
    agent.cumulative_wall_clock_seconds = 0.0
    agent.completed_transitions = 0
    agent._metrics_rows = {"episodes.csv": 0, "losses.csv": 0}
    agent._replay_restored_unmarked = False
    return agent


def _record_training(agent):
    agent.ReplayMemory.add_frames(
        np.full((agent.num_envs, 84, 84), 42, dtype=np.uint8),
        np.zeros(agent.num_envs, dtype=int),
        np.ones(agent.num_envs),
        np.zeros(agent.num_envs, dtype=bool),
    )
    agent.transition_nums = [100]
    agent.completed_transitions = 103
    agent.averaged_losses = [0.5]
    agent.rewards = [10.0]


def _published(path):
    return CheckpointStore(path).current()


def test_checkpoint_restores_next_learner_rng_draws(tmp_path):
    def draws():
        cuda_draws = [torch.rand(4, device=f'cuda:{i}').tolist() for i in range(torch.cuda.device_count())]
        return random.random(), np.random.random(4).tolist(), torch.rand(4).tolist(), cuda_draws

    agent = _agent(1)
    draws()
    agent.save(tmp_path, write_replay_memory=False)
    expected = draws()
    resumed = _agent(1)
    resumed.load(tmp_path)
    assert draws() == expected


@pytest.mark.parametrize("write_replay_memory", [True, False])
def test_save_before_training_is_resumable(tmp_path, write_replay_memory):
    agent = _agent(2)
    path = tmp_path / "checkpoint"

    agent.save(str(path), write_replay_memory=write_replay_memory)

    generation, manifest = _published(path)
    assert manifest["num_envs"] == 2
    assert (generation / "history" / "train_history_0").exists()
    assert (manifest["replay_snapshot"] is not None) is write_replay_memory
    resumed = _agent(2)
    resumed.load(str(path))
    assert resumed.completed_transitions == 0
    assert resumed.losses == resumed.transition_nums == resumed.averaged_losses == resumed.rewards == []


def test_missing_replay_snapshot_clears_preexisting_buffers(tmp_path):
    agent = _agent(2)
    agent.save(str(tmp_path), write_replay_memory=False)
    resumed = _agent(2)
    _record_training(resumed)

    resumed.load(str(tmp_path))

    assert all(buffer.count == 0 and buffer.idx == 0 for buffer in resumed.ReplayMemory.buffers)


def test_missing_later_replay_shard_is_not_treated_as_absent_snapshot(tmp_path):
    agent = _agent(2)
    _record_training(agent)
    agent.save(str(tmp_path))
    _, manifest = _published(tmp_path)
    (tmp_path / "replay_snapshots" / manifest["replay_snapshot"] / "env_1" / "replay_memory.npz").unlink()
    resumed = _agent(2)
    _record_training(resumed)

    with pytest.raises(ValueError, match="Incomplete replay memory snapshot"):
        resumed.load(str(tmp_path))

    assert all(buffer.count == 1 for buffer in resumed.ReplayMemory.buffers)


def test_missing_referenced_replay_is_not_treated_as_absent(tmp_path):
    agent = _agent(2)
    _record_training(agent)
    agent.save(str(tmp_path))
    _, manifest = _published(tmp_path)
    (tmp_path / "replay_snapshots" / manifest["replay_snapshot"]).rename(tmp_path / "removed-replay")
    resumed = _agent(2)

    with pytest.raises(FileNotFoundError, match="Referenced replay snapshot"):
        resumed.load(str(tmp_path))


def test_model_history_can_advance_without_rewriting_replay(tmp_path):
    agent = _agent(2)
    _record_training(agent)
    agent.save(str(tmp_path))
    first_generation, manifest = _published(tmp_path)
    replay_id = manifest["replay_snapshot"]

    agent.completed_transitions = 150
    agent.rewards.append(20.0)
    agent.save(str(tmp_path), write_replay_memory=False)
    generation, manifest = _published(tmp_path)

    assert generation != first_generation
    assert manifest["replay_snapshot"] == replay_id
    assert not first_generation.exists()
    resumed = _agent(2)
    resumed.load(str(tmp_path))
    assert resumed.completed_transitions == 150
    assert resumed.rewards == [10.0, 20.0]
    assert resumed.ReplayMemory.count == agent.ReplayMemory.count


def test_branch_checkpoint_keeps_loaded_replay_without_source_dependency(tmp_path):
    source = tmp_path / "source"
    branch = tmp_path / "branch"
    original = _agent(2)
    _record_training(original)
    original.save(str(source))
    source_generation, source_manifest = _published(source)
    source_pointer = (source / "current.json").read_bytes()

    resumed = _agent(2)
    resumed.load(str(source))
    resumed.save(str(branch))
    resumed.completed_transitions = 150
    resumed.save(str(branch), write_replay_memory=False)

    _, branch_manifest = _published(branch)
    assert branch_manifest["replay_snapshot"] is not None
    assert branch_manifest["replay_snapshot"] != source_manifest["replay_snapshot"]
    assert (source / "current.json").read_bytes() == source_pointer
    assert source_generation.exists()

    loaded = _agent(2)
    loaded.load(str(branch))
    assert loaded.completed_transitions == 150
    for saved, restored in zip(original.ReplayMemory.buffers, loaded.ReplayMemory.buffers):
        np.testing.assert_array_equal(restored.frames, saved.frames)
        assert restored.count == saved.count


def test_branch_restores_committed_metrics_under_new_checkpoint(tmp_path):
    source = tmp_path / "source"
    branch = tmp_path / "branch"
    source_metrics = source / "metrics"
    source_metrics.mkdir(parents=True)
    for name, header in (
        ("episodes.csv", ["transition_num", "episode_num", "episode_reward", "epsilon", "wall_clock_elapsed_seconds"]),
        ("losses.csv", ["transition_num", "avg_loss"]),
    ):
        with (source_metrics / name).open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(header)
            writer.writerow([5] * len(header))
    agent = _agent(1)
    agent.checkpoint_path = source
    agent._metrics_rows = {"episodes.csv": 1, "losses.csv": 1}
    agent.save(str(source))
    with (source_metrics / "episodes.csv").open("a", newline="") as file:
        csv.writer(file).writerow([10] * 5)
    before = {name: (source_metrics / name).read_bytes() for name in ("episodes.csv", "losses.csv")}

    resumed = _agent(1)
    resumed.checkpoint_path = branch
    resumed.load(str(source))
    resumed.save(str(branch))

    assert (branch / "metrics" / "episodes.csv").read_text().splitlines() == [
        "transition_num,episode_num,episode_reward,epsilon,wall_clock_elapsed_seconds", "5,5,5,5,5",
    ]
    assert {name: (source_metrics / name).read_bytes() for name in before} == before
    assert _published(branch)[1]["metric_rows"] == {"episodes.csv": 1, "losses.csv": 1}


def test_interrupted_agent_save_loads_previous_model_and_history(tmp_path):
    agent = _agent(2)
    _record_training(agent)
    agent.save(str(tmp_path))
    previous = _published(tmp_path)
    agent.completed_transitions = 150
    agent.save_train_history = Mock(side_effect=RuntimeError("interrupted history write"))

    with pytest.raises(RuntimeError, match="interrupted history write"):
        agent.save(str(tmp_path), write_replay_memory=False)

    assert _published(tmp_path) == previous
    resumed = _agent(2)
    resumed.load(str(tmp_path))
    assert resumed.completed_transitions == 103
    assert resumed.rewards == [10.0]
    assert resumed.ReplayMemory.count == agent.ReplayMemory.count
    torch.testing.assert_close(resumed.MainModel.state_dict(), agent.MainModel.state_dict())


@pytest.mark.parametrize("num_envs", [1, 2])
@pytest.mark.parametrize("write_replay_memory", [True, False])
@pytest.mark.parametrize("optimizer", ["adam", "rmsprop"])
def test_matching_num_envs_restores_checkpoint(tmp_path, num_envs, write_replay_memory, optimizer):
    agent = _agent(num_envs, optimizer)
    _record_training(agent)
    agent.TargetModel.set_weights(agent.MainModel.get_weights())
    loss = agent.MainModel(torch.rand(2, 4, 84, 84)).square().mean()
    loss.backward()
    agent.MainModel.optimizer.step()
    assert agent.MainModel.optimizer.state
    assert any(
        not torch.equal(weights, agent.TargetModel.state_dict()[name])
        for name, weights in agent.MainModel.state_dict().items()
    )
    agent.save(str(tmp_path), write_replay_memory=write_replay_memory)

    resumed = _agent(num_envs, optimizer)
    resumed.load(str(tmp_path))

    assert resumed.completed_transitions == 103
    assert resumed.averaged_losses == agent.averaged_losses
    assert resumed.rewards == agent.rewards
    assert resumed.ReplayMemory.count == (num_envs if write_replay_memory else 0)
    if write_replay_memory:
        for saved, loaded in zip(agent.ReplayMemory.buffers, resumed.ReplayMemory.buffers):
            np.testing.assert_array_equal(loaded.frames, saved.frames)
            assert loaded.idx == saved.idx
    torch.testing.assert_close(resumed.MainModel.state_dict(), agent.MainModel.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(resumed.TargetModel.state_dict(), agent.TargetModel.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(
        resumed.MainModel.optimizer.state_dict(), agent.MainModel.optimizer.state_dict(), rtol=0, atol=0
    )


@pytest.mark.parametrize("filename, state_name", [
    ("model.pth", "main model"),
    ("target.pth", "target model"),
])
def test_missing_model_state_is_rejected(tmp_path, filename, state_name):
    agent = _agent(1)
    _record_training(agent)
    agent.save(str(tmp_path))
    generation, _ = _published(tmp_path)
    (generation / "model" / filename).unlink()
    resumed = _agent(1)
    resumed.MainModel.load_model = Mock()
    resumed.TargetModel.set_weights = Mock()

    with pytest.raises(FileNotFoundError, match=f"Missing {state_name} state"):
        resumed.load(str(tmp_path))

    resumed.MainModel.load_model.assert_not_called()
    resumed.TargetModel.set_weights.assert_not_called()


@pytest.mark.parametrize("saved_num_envs, requested_num_envs", [(1, 2), (2, 1)])
@pytest.mark.parametrize("write_replay_memory", [True, False])
def test_mismatched_num_envs_rejected_before_any_state_load(
    tmp_path, saved_num_envs, requested_num_envs, write_replay_memory, monkeypatch
):
    agent = _agent(saved_num_envs)
    _record_training(agent)
    agent.save(str(tmp_path), write_replay_memory=write_replay_memory)
    resumed = _agent(requested_num_envs)
    loaders = []
    for name in ("load_replay_memory", "load_model", "load_train_history"):
        loader = Mock(wraps=getattr(resumed, name))
        monkeypatch.setattr(resumed, name, loader)
        loaders.append(loader)

    with pytest.raises(ValueError, match=rf"Resume with --num-envs {saved_num_envs}") as error:
        resumed.load(str(tmp_path))

    assert f"requested num_envs ({requested_num_envs})" in str(error.value)
    for loader in loaders:
        loader.assert_not_called()
    assert all(buffer.count == 0 for buffer in resumed.ReplayMemory.buffers)


def test_unpublished_checkpoint_cannot_be_loaded(tmp_path):
    agent = SpaceInvaderAgent.__new__(SpaceInvaderAgent)
    agent.num_envs = 1

    with pytest.raises(FileNotFoundError, match="current.json"):
        agent.load(str(tmp_path))


def _training_agent(num_envs, memory_warmup, average_loss_freq):
    agent = _agent(num_envs)
    states = torch.zeros(num_envs, 4, 84, 84, dtype=torch.uint8)
    frames = torch.zeros(num_envs, 84, 84, dtype=torch.uint8)
    info = {"lives": np.full(num_envs, 3)}
    agent.vec_env = Mock()
    agent._initial_env_seed = None
    agent.Preprocessor = Mock()
    agent.vec_env.reset.return_value = (None, info)
    agent.Preprocessor.initialize_state_vec.return_value = states
    agent.Preprocessor.step_with_skip_vec.return_value = (
        None, np.ones(num_envs), np.zeros(num_envs, dtype=bool), np.zeros(num_envs, dtype=bool), info,
    )
    agent.Preprocessor.new_state_vec.return_value = (states, frames)
    agent.ExploreVsExploit = Mock(return_value=np.zeros(num_envs, dtype=int))
    agent.ExploreVsExploit.get_epsilon.return_value = 0.5
    agent.update_step = Mock(return_value=torch.tensor(0.5))
    agent.checkpoint_freq = 5
    agent.replay_checkpoint_freq = 10
    agent.memory_warmup = memory_warmup
    agent.update_main_freq = 1
    agent.update_target_freq = 100
    agent.average_loss_freq = average_loss_freq
    agent.log_freq = 100
    agent.max_train_transitions = 8
    return agent


def test_episode_finishing_on_checkpoint_step_is_committed_with_its_csv_row(tmp_path):
    agent = _training_agent(1, memory_warmup=0, average_loss_freq=1)
    agent.max_train_transitions = 1
    agent.log_freq = 1
    agent._logged_reward_idx = agent._logged_loss_idx = 0
    agent.checkpoint_freq = agent.replay_checkpoint_freq = 1
    agent.checkpoint_path = str(tmp_path / "checkpoint")
    info = {"lives": np.array([0])}
    agent.Preprocessor.step_with_skip_vec.return_value = (
        None, np.array([7.0]), np.array([True]), np.array([False]), info,
    )

    agent.train()

    manifest = _published(agent.checkpoint_path)[1]
    assert manifest["metric_rows"] == {"episodes.csv": 1, "losses.csv": 1}
    with (tmp_path / "checkpoint" / "metrics" / "episodes.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert rows[0]["transition_num"] == "1"
    assert rows[0]["episode_reward"] == "7.0"
    resumed = _training_agent(1, memory_warmup=0, average_loss_freq=1)
    resumed.checkpoint_path = agent.checkpoint_path
    resumed.load(agent.checkpoint_path)
    assert resumed.rewards == [7.0]


def test_resume_reconciles_metrics_ahead_of_checkpoint(tmp_path):
    agent = _training_agent(1, memory_warmup=100, average_loss_freq=100)
    agent.max_train_transitions = 1
    agent.checkpoint_path = str(tmp_path / "checkpoint")
    agent.checkpoint_freq = agent.replay_checkpoint_freq = 1
    agent.train()
    loss_csv = tmp_path / "checkpoint" / "metrics" / "losses.csv"
    with loss_csv.open("a", newline="") as file:
        csv.writer(file).writerow([2, 0.5])

    resumed = _training_agent(1, memory_warmup=100, average_loss_freq=100)
    resumed.checkpoint_path = agent.checkpoint_path
    resumed.load(agent.checkpoint_path)

    assert loss_csv.read_text().splitlines() == ["transition_num,avg_loss"]


@pytest.mark.parametrize("num_envs", [1, 3])
@pytest.mark.parametrize("memory_warmup, average_loss_freq", [
    (100, 100), (0, 100), (0, 7),
], ids=["pre-warmup", "pre-first-average", "between-reports"])
def test_exact_progress_through_periodic_save_repeat_and_resume(
    tmp_path, num_envs, memory_warmup, average_loss_freq,
):
    agent = _training_agent(num_envs, memory_warmup, average_loss_freq)
    agent.checkpoint_path = str(tmp_path / "periodic")

    agent.train()

    collected = 9 if num_envs == 3 else 8
    checkpoint_count = 6 if num_envs == 3 else 5
    assert agent.completed_transitions == agent.ReplayMemory.count == collected
    assert agent.Preprocessor.initialize_state_vec.call_count == 1
    generation, manifest = _published(tmp_path / "periodic")
    with open(generation / f"history/train_history_{checkpoint_count}", "rb") as file:
        periodic_history = pickle.load(file)
    assert periodic_history["completed_transitions"] == checkpoint_count
    assert manifest["replay_snapshot"] is None

    resumed = _training_agent(num_envs, memory_warmup, average_loss_freq)
    resumed.load(agent.checkpoint_path)
    assert resumed.completed_transitions == checkpoint_count
    assert resumed.losses == periodic_history["losses"]
    assert resumed.transition_nums == periodic_history["transition_nums"]
    resumed.train()
    assert resumed.ExploreVsExploit.call_args_list[0].args[1] == checkpoint_count + 1
    assert resumed.completed_transitions == checkpoint_count + collected

    agent.train()
    assert agent.completed_transitions == agent.ReplayMemory.count == 2 * collected
    assert [call.args[1] for call in agent.ExploreVsExploit.call_args_list] == list(
        range(1, 2 * collected + 1, num_envs)
    )
    if memory_warmup:
        assert agent.losses == agent.averaged_losses == agent.transition_nums == []
    elif average_loss_freq == 100:
        assert agent.losses
        assert agent.transition_nums == []
    else:
        assert agent.transition_nums[-1] < agent.completed_transitions

    agent.save(agent.checkpoint_path)
    resumed.load(agent.checkpoint_path)
    assert resumed.completed_transitions == 2 * collected
    assert resumed.losses == agent.losses
    assert resumed.transition_nums == agent.transition_nums
    assert resumed.averaged_losses == agent.averaged_losses
    assert resumed.rewards == agent.rewards
    assert resumed.cumulative_wall_clock_seconds == agent.cumulative_wall_clock_seconds


def test_missing_history_rejected_before_loading_models_or_replay(tmp_path):
    saved = _agent(1)
    saved.save(str(tmp_path))
    generation, _ = _published(tmp_path)
    (generation / "history" / "train_history_0").unlink()
    agent = _agent(1)
    agent.load_model = Mock()
    agent.load_replay_memory = Mock()

    with pytest.raises(FileNotFoundError, match="No train_history_"):
        agent.load(str(tmp_path))

    agent.load_model.assert_not_called()
    agent.load_replay_memory.assert_not_called()
    assert agent.completed_transitions == 0


def test_resume_marks_restart_boundary_once_per_load(tmp_path):
    agent = _training_agent(2, memory_warmup=100, average_loss_freq=100)
    agent.train()
    agent.save(str(tmp_path / "final"))
    seam_positions = [(buffer.idx - 1) % buffer.capacity for buffer in agent.ReplayMemory.buffers]
    saved_boundary = [buffer.boundary.copy() for buffer in agent.ReplayMemory.buffers]

    resumed = _training_agent(2, memory_warmup=100, average_loss_freq=100)
    resumed.load(str(tmp_path / "final"))
    # load alone stays byte-faithful; the seal is applied only when training appends
    for buffer, saved in zip(resumed.ReplayMemory.buffers, saved_boundary):
        np.testing.assert_array_equal(buffer.boundary, saved)

    resumed.train()
    for buffer, seam in zip(resumed.ReplayMemory.buffers, seam_positions):
        assert buffer.boundary[seam]
        # mocked envs never signal life loss, so this boundary can only be the restart mark
        assert buffer.boundary.sum() == 1

    boundary_after_first = [buffer.boundary.copy() for buffer in resumed.ReplayMemory.buffers]
    resumed.train()
    for buffer, first_run in zip(resumed.ReplayMemory.buffers, boundary_after_first):
        np.testing.assert_array_equal(buffer.boundary, first_run)


@pytest.mark.parametrize("branch", [False, True])
@pytest.mark.parametrize("ahead", [False, True])
def test_best_evaluation_survives_resume(tmp_path, branch, ahead):
    source = tmp_path / "run"
    destination = tmp_path / "branch" if branch else source
    agent = _agent(1)
    agent.checkpoint_path = source
    agent.completed_transitions = 10
    assert agent.record_evaluation(12.5)
    agent.save(source, write_replay_memory=False)
    if ahead:
        with torch.no_grad():
            agent.MainModel.fc2.bias.add_(1)
        assert agent.record_evaluation(15, completed_transitions=20)
    score, count = (15, 20) if ahead else (12.5, 10)
    original = WeightsStore(source)
    best_bytes = (original.best / "model.pth").read_bytes()
    metadata = original.best_metadata()
    pointer = (source / "current.json").read_bytes()

    resumed = _agent(1)
    resumed.checkpoint_path = destination
    resumed.load(source)
    assert resumed.completed_transitions == 10
    assert (resumed.best_eval_score, resumed.best_eval_transitions) == (score, count)
    if branch:
        resumed.save(destination)
    store = WeightsStore(destination)
    with torch.no_grad():
        resumed.MainModel.fc2.bias.add_(5)
    resumed.completed_transitions = 30
    assert not resumed.record_evaluation(score - 1)
    assert not resumed.record_evaluation(score)
    assert store.best_metadata() == metadata
    assert (store.best / "model.pth").read_bytes() == best_bytes
    assert resumed.record_evaluation(score + 1)
    assert store.best_metadata()["completed_transitions"] == 30
    assert store.best_metadata()["evaluation_score"] == score + 1
    weights = torch.load(store.best / "model.pth", weights_only=True)
    assert torch.equal(weights["fc2.bias"], resumed.MainModel.fc2.bias)
    assert (source / "current.json").read_bytes() == pointer
    if branch:
        assert original.best_metadata() == metadata
        assert (original.best / "model.pth").read_bytes() == best_bytes


def test_history_preserves_best_without_a_weights_directory(tmp_path):
    agent = _agent(1)
    assert agent.record_evaluation(7.5, completed_transitions=3)
    agent.save(tmp_path, write_replay_memory=False)
    resumed = _agent(1)
    resumed.load(tmp_path)
    assert (resumed.best_eval_score, resumed.best_eval_transitions) == (7.5, 3)
    assert not resumed.record_evaluation(6)
    with pytest.raises(ValueError, match="evaluation_score"):
        resumed.record_evaluation(float("nan"))
    assert not (tmp_path / "weights").exists()


@pytest.mark.parametrize("frequency, expected", [(None, []), (4, ["weights_6.pth", "weights_9.pth"])])
def test_periodic_weights_follow_vector_ticks_without_checkpoint(tmp_path, frequency, expected):
    agent = _training_agent(3, memory_warmup=100, average_loss_freq=100)
    agent.checkpoint_path = tmp_path
    agent.checkpoint_freq = 100
    agent.periodic_weights_freq = frequency
    agent.train()
    store = WeightsStore(tmp_path)
    assert [path.name for path in store.list_snapshots()] == expected
    assert store.path.exists() == bool(expected)
    assert not (tmp_path / "current.json").exists()
    for path in store.list_snapshots():
        assert torch.load(path, weights_only=True).keys() == agent.MainModel.state_dict().keys()
