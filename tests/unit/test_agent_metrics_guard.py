"""
Unit tests for SpaceInvaderAgent._guard_against_unrelated_run (see GitHub issue #13: a fresh,
non-resumed train() run must not silently append onto a metrics CSV left over from a prior,
unrelated run).
"""
import csv

import pytest

from src.agent.agent import SpaceInvaderAgent


def _write_csv(path, header, rows=()):
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for row in rows:
            writer.writerow(row)


def test_guard_allows_missing_file(tmp_path):
    SpaceInvaderAgent._guard_against_unrelated_run(str(tmp_path / "episodes.csv"))


def test_guard_allows_header_only_file(tmp_path):
    path = tmp_path / "episodes.csv"
    _write_csv(path, ["transition_num", "episode_num"])

    SpaceInvaderAgent._guard_against_unrelated_run(str(path))


def test_guard_rejects_file_with_data_rows(tmp_path):
    path = tmp_path / "episodes.csv"
    _write_csv(path, ["transition_num", "episode_num"], rows=[[100, 1]])

    with pytest.raises(FileExistsError):
        SpaceInvaderAgent._guard_against_unrelated_run(str(path))


def test_train_raises_before_resume_when_metrics_dir_has_prior_run(tmp_path, monkeypatch):
    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir()
    _write_csv(metrics_dir / "episodes.csv",
               ["transition_num", "episode_num", "episode_reward", "epsilon", "wall_clock_elapsed_seconds"],
               rows=[[100, 1, 5.0, 0.5, 1.0]])

    agent = SpaceInvaderAgent.__new__(SpaceInvaderAgent)
    agent.checkpoint_path = tmp_path
    agent._metrics_rows = {"episodes.csv": 0, "losses.csv": 0}
    agent.completed_transitions = 0

    with pytest.raises(FileExistsError):
        agent.train()


def test_train_does_not_guard_a_resumed_run_even_with_prior_data(tmp_path):
    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir()
    _write_csv(metrics_dir / "episodes.csv",
               ["transition_num", "episode_num", "episode_reward", "epsilon", "wall_clock_elapsed_seconds"],
               rows=[[100, 1, 5.0, 0.5, 1.0]])
    _write_csv(metrics_dir / "losses.csv", ["transition_num", "avg_loss"], rows=[[100, 0.1]])

    agent = SpaceInvaderAgent.__new__(SpaceInvaderAgent)
    agent.checkpoint_path = tmp_path
    agent._metrics_rows = {"episodes.csv": 0, "losses.csv": 0}
    agent.completed_transitions = 100  # resumed
    agent.max_train_transitions = 0  # keeps train()'s while-loop from ever running
    agent.rewards = []
    agent.cumulative_wall_clock_seconds = 0.0

    agent.train()  # must not raise, even though the CSVs already have data rows
