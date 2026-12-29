from dataclasses import asdict
import json
from pathlib import Path
import sys
from uuid import UUID
from unittest.mock import MagicMock, call

import pytest

from scripts import train
from src.utils.checkpoint_store import CheckpointStore
from src.utils.training_config import TrainingConfig


def publish_config(source, **settings):
    CheckpointStore(source).publish({'num_envs': 1, 'training_config': asdict(TrainingConfig(**settings))},
                                    lambda gen: None)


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


def test_fresh_run_uses_empty_destination(tmp_path, monkeypatch):
    destination = tmp_path / "run"
    destination.mkdir()
    monkeypatch.setattr(sys, "argv", ["train.py", "--save-path", str(destination)])
    agent_class = MagicMock()
    monkeypatch.setattr(train, "SpaceInvaderAgent", agent_class)

    train.main()

    assert agent_class.call_args.kwargs["checkpoint_path"] == str(destination)
    agent_class.return_value.load.assert_not_called()
    agent_class.return_value.save.assert_called_once_with(str(destination))


def test_fresh_run_default_destination(tmp_path, monkeypatch):
    monkeypatch.setattr(train, 'RESULTS', tmp_path)
    monkeypatch.setattr(sys, "argv", ["train.py"])
    agent_class = MagicMock()
    monkeypatch.setattr(train, "SpaceInvaderAgent", agent_class)

    train.main()

    destination = Path(agent_class.call_args.kwargs["checkpoint_path"])
    assert destination.parent == tmp_path / 'outputs'
    assert destination.name == f"checkpoint_{UUID(destination.name.removeprefix('checkpoint_'))}"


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
    publish_config(source)
    monkeypatch.setattr(sys, "argv", ["train.py", "--resume-from", str(source)])
    agent_class = MagicMock()
    monkeypatch.setattr(train, "SpaceInvaderAgent", agent_class)

    train.main()

    assert agent_class.call_args.kwargs["checkpoint_path"] == str(source)
    agent_class.return_value.load.assert_called_once_with(str(source))
    agent_class.return_value.save.assert_called_once_with(str(source))


def test_explicit_source_alias_is_not_a_branch(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    publish_config(source)
    monkeypatch.setattr(sys, "argv", ["train.py", "--resume-from", str(source),
                                    "--save-path", str(source / ".." / "source")])
    agent_class = MagicMock()
    monkeypatch.setattr(train, "SpaceInvaderAgent", agent_class)

    train.main()

    agent_class.return_value.save.assert_called_once_with(str(source))


def test_branch_seeds_replay_before_training_without_writing_source(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    publish_config(source)
    pointer = (source / 'current.json').read_bytes()
    destination = tmp_path / "branch"
    monkeypatch.setattr(sys, "argv", ["train.py", "--resume-from", str(source),
                                    "--save-path", str(destination)])
    agent_class = MagicMock()
    monkeypatch.setattr(train, "SpaceInvaderAgent", agent_class)

    train.main()

    agent = agent_class.return_value
    assert agent_class.call_args.kwargs["checkpoint_path"] == str(destination)
    assert agent.method_calls[:3] == [call.load(str(source)), call.save(str(destination)), call.train()]
    assert agent.save.call_count == 2
    assert (source / "current.json").read_bytes() == pointer


@pytest.mark.parametrize("destination_inside_source", [False, True])
def test_branch_rejects_occupied_or_nested_destination(tmp_path, monkeypatch, destination_inside_source):
    source = tmp_path / "source"
    source.mkdir()
    publish_config(source)
    pointer = (source / 'current.json').read_bytes()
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
    assert (source / "current.json").read_bytes() == pointer


def test_json_named_run_and_cli_precedence(tmp_path, monkeypatch):
    monkeypatch.setattr(train, 'RESULTS', tmp_path)
    (tmp_path / 'inputs').mkdir()
    (tmp_path / 'inputs' / 'experiment.json').write_text(json.dumps({
        'double_dqn': True, 'run_name': 'experiment', 'optimizer': 'adam', 'checkpoint_freq': 500,
    }))
    monkeypatch.setattr(sys, 'argv', ['train.py', '--config', 'experiment.json', '--no-double-dqn',
                                     '--seed', '0', '--deterministic'])
    agent_class = MagicMock()
    monkeypatch.setattr(train, 'SpaceInvaderAgent', agent_class)
    train.main()
    kwargs = agent_class.call_args.kwargs
    assert kwargs['optimizer'] == 'adam' and kwargs['double_dqn'] is False
    assert kwargs['seed'] == 0 and kwargs['deterministic'] is True
    assert kwargs['replay_checkpoint_freq'] == 500 and kwargs['discount'] == 0.99
    assert kwargs['checkpoint_path'] == str(tmp_path / 'outputs' / 'experiment')


@pytest.mark.parametrize('invalid', [[], {'typo': 1}, {'double_dqn': 'false'}, {'batch_size': True},
                                     {'num_envs': 0}, {'discount': 2}, {'replay_checkpoint_freq': 7},
                                     {'run_name': '../elsewhere'}, {'seed': True}, {'seed': -1},
                                     {'seed': 2**32}, {'deterministic': True}])
def test_invalid_config_fails_before_agent_creation(tmp_path, monkeypatch, invalid):
    path = tmp_path / 'invalid.json'
    path.write_text(json.dumps(invalid))
    monkeypatch.setattr(sys, 'argv', ['train.py', '--config', str(path)])
    agent_class = MagicMock()
    monkeypatch.setattr(train, 'SpaceInvaderAgent', agent_class)
    with pytest.raises(ValueError):
        train.main()
    agent_class.assert_not_called()


@pytest.mark.parametrize('override', [['--optimizer', 'adam'], ['--no-double-dqn']])
def test_resume_rejects_incompatible_cli_before_agent_creation(tmp_path, monkeypatch, override):
    publish_config(tmp_path, double_dqn=True)
    monkeypatch.setattr(sys, 'argv', ['train.py', '--resume-from', str(tmp_path), *override])
    agent_class = MagicMock()
    monkeypatch.setattr(train, 'SpaceInvaderAgent', agent_class)
    with pytest.raises(ValueError, match='Cannot resume'):
        train.main()
    agent_class.assert_not_called()


@pytest.mark.parametrize("frequency", [0, -1, True, 1.5, "5"])
def test_periodic_weights_requires_a_positive_integer(frequency):
    with pytest.raises(ValueError, match="periodic_weights_freq"):
        TrainingConfig(periodic_weights_freq=frequency)


@pytest.mark.parametrize("saved, flags, expected", [
    (None, [], None),
    (None, ["--periodic-weights-freq", "7"], 7),
    (7, [], 7),
    (7, ["--periodic-weights-freq", "1"], 1),
    (7, ["--no-periodic-weights"], None),
])
def test_resume_can_change_periodic_weights(tmp_path, monkeypatch, saved, flags, expected):
    publish_config(tmp_path, periodic_weights_freq=saved)
    monkeypatch.setattr(sys, "argv", ["train.py", "--resume-from", str(tmp_path), *flags])
    agent_class = MagicMock()
    monkeypatch.setattr(train, "SpaceInvaderAgent", agent_class)
    train.main()
    assert agent_class.call_args.kwargs["periodic_weights_freq"] == expected
