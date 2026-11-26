import sys
from unittest.mock import MagicMock, call

import pytest

from scripts import train


@pytest.mark.parametrize("double_dqn", [False, True])
def test_double_dqn_argument(double_dqn, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train.py"] + (["--double-dqn"] if double_dqn else []))

    assert train.parse_args().double_dqn is double_dqn


@pytest.mark.parametrize("double_dqn", [False, True])
def test_main_passes_algorithm_to_agent(double_dqn, monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(sys, "argv", ["train.py", "--save-path", str(tmp_path / "run")]
                        + (["--double-dqn"] if double_dqn else []))
    agent_class = MagicMock()
    monkeypatch.setattr(train, "SpaceInvaderAgent", agent_class)

    train.main()

    assert agent_class.call_args.kwargs["double_dqn"] is double_dqn
    agent_class.return_value.train.assert_called_once_with()
    agent_class.return_value.close.assert_called_once_with()
    algorithm = "Double DQN" if double_dqn else "DQN"
    assert f"Using algorithm: {algorithm}\n" in capsys.readouterr().out


def test_max_train_transitions_flag_is_passed_to_agent(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["train.py", "--max-train-transitions", "17",
                                    "--save-path", str(tmp_path / "run")])
    agent_class = MagicMock()
    monkeypatch.setattr(train, "SpaceInvaderAgent", agent_class)

    train.main()

    assert agent_class.call_args.kwargs["max_train_transitions"] == 17


def test_fresh_run_uses_empty_destination_and_its_metrics_directory(tmp_path, monkeypatch):
    destination = tmp_path / "run"
    destination.mkdir()
    monkeypatch.setattr(sys, "argv", ["train.py", "--save-path", str(destination)])
    agent_class = MagicMock()
    monkeypatch.setattr(train, "SpaceInvaderAgent", agent_class)

    train.main()

    assert agent_class.call_args.kwargs["checkpoint_path"] == str(destination)
    assert agent_class.call_args.kwargs["metrics_dir"] == str(destination / "metrics")
    agent_class.return_value.load.assert_not_called()
    agent_class.return_value.save.assert_called_once_with(str(destination))


def test_fresh_run_default_destination(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["train.py"])
    agent_class = MagicMock()
    monkeypatch.setattr(train, "SpaceInvaderAgent", agent_class)

    train.main()

    destination = tmp_path / "scripts" / "output"
    assert agent_class.call_args.kwargs["checkpoint_path"] == str(destination)
    assert agent_class.call_args.kwargs["metrics_dir"] == str(destination / "metrics")


@pytest.mark.parametrize("as_file", [False, True])
def test_fresh_run_rejects_nonempty_destination_before_agent_creation(tmp_path, monkeypatch, as_file):
    destination = tmp_path / "run"
    if as_file:
        destination.write_text("occupied")
    else:
        destination.mkdir()
        (destination / "notes").write_text("occupied")
    monkeypatch.setattr(sys, "argv", ["train.py", "--save-path", str(destination)])
    agent_class = MagicMock()
    monkeypatch.setattr(train, "SpaceInvaderAgent", agent_class)

    with pytest.raises(ValueError, match="must be empty"):
        train.main()

    agent_class.assert_not_called()


def test_resume_defaults_to_source_for_periodic_and_final_saves(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "current.json").write_text("published")
    monkeypatch.setattr(sys, "argv", ["train.py", "--resume-from", str(source)])
    agent_class = MagicMock()
    monkeypatch.setattr(train, "SpaceInvaderAgent", agent_class)

    train.main()

    assert agent_class.call_args.kwargs["checkpoint_path"] == str(source)
    assert agent_class.call_args.kwargs["metrics_dir"] == str(source / "metrics")
    agent_class.return_value.load.assert_called_once_with(str(source))
    agent_class.return_value.save.assert_called_once_with(str(source))


def test_explicit_source_alias_is_not_a_branch(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "current.json").write_text("published")
    monkeypatch.setattr(sys, "argv", ["train.py", "--resume-from", str(source),
                                    "--save-path", str(source / ".." / "source")])
    agent_class = MagicMock()
    monkeypatch.setattr(train, "SpaceInvaderAgent", agent_class)

    train.main()

    agent_class.return_value.save.assert_called_once_with(str(source))


def test_branch_seeds_replay_before_training_without_writing_source(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "current.json").write_text("published")
    destination = tmp_path / "branch"
    monkeypatch.setattr(sys, "argv", ["train.py", "--resume-from", str(source),
                                    "--save-path", str(destination)])
    agent_class = MagicMock()
    monkeypatch.setattr(train, "SpaceInvaderAgent", agent_class)

    train.main()

    agent = agent_class.return_value
    assert agent_class.call_args.kwargs["checkpoint_path"] == str(destination)
    assert agent_class.call_args.kwargs["metrics_dir"] == str(destination / "metrics")
    assert agent.method_calls[:3] == [call.load(str(source)), call.save(str(destination)), call.train()]
    assert agent.save.call_count == 2
    assert (source / "current.json").read_text() == "published"


@pytest.mark.parametrize("destination_inside_source", [False, True])
def test_branch_rejects_occupied_or_nested_destination(tmp_path, monkeypatch, destination_inside_source):
    source = tmp_path / "source"
    source.mkdir()
    (source / "current.json").write_text("published")
    destination = source / "branch" if destination_inside_source else tmp_path / "branch"
    if not destination_inside_source:
        destination.mkdir()
        (destination / "current.json").write_text("published")
    monkeypatch.setattr(sys, "argv", ["train.py", "--resume-from", str(source),
                                    "--save-path", str(destination)])
    agent_class = MagicMock()
    monkeypatch.setattr(train, "SpaceInvaderAgent", agent_class)

    with pytest.raises(ValueError, match="inside source|must be empty"):
        train.main()

    agent_class.assert_not_called()
    assert (source / "current.json").read_text() == "published"


def test_branch_rejects_metrics_override_inside_source(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    monkeypatch.setattr(sys, "argv", ["train.py", "--resume-from", str(source),
                                    "--save-path", str(tmp_path / "branch"),
                                    "--metrics-dir", str(source / "metrics")])
    agent_class = MagicMock()
    monkeypatch.setattr(train, "SpaceInvaderAgent", agent_class)

    with pytest.raises(ValueError, match="metrics directory.*inside source"):
        train.main()

    agent_class.assert_not_called()


def test_branch_allows_explicit_metrics_directory_outside_source(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    destination = tmp_path / "branch"
    metrics = tmp_path / "other-metrics"
    monkeypatch.setattr(sys, "argv", ["train.py", "--resume-from", str(source),
                                    "--save-path", str(destination), "--metrics-dir", str(metrics)])
    agent_class = MagicMock()
    monkeypatch.setattr(train, "SpaceInvaderAgent", agent_class)

    train.main()

    assert agent_class.call_args.kwargs["metrics_dir"] == str(metrics)
