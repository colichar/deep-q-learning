import json
import sys

import pytest

from scripts import train
from src.utils.checkpoint_store import CheckpointStore


@pytest.mark.integration
def test_resume_from_persisted_config_after_input_is_removed(tmp_path, monkeypatch):
    monkeypatch.setattr(train, 'RESULTS', tmp_path)
    inputs = tmp_path / 'inputs'
    inputs.mkdir()
    config = inputs / 'pilot.json'
    config.write_text(json.dumps({'run_name': 'pilot', 'memory_size': 32, 'double_dqn': True,
                                  'max_train_transitions': 2, 'checkpoint_freq': 2}))
    monkeypatch.setattr(sys, 'argv', ['train.py', '--config', 'pilot.json'])
    train.main()
    config.unlink()

    source = tmp_path / 'outputs' / 'pilot'
    store = CheckpointStore(source)
    original = store.current()[1]['training_config']
    assert original['double_dqn'] and original['replay_checkpoint_freq'] == 2
    monkeypatch.setattr(sys, 'argv', ['train.py', '--resume-from', str(source), '--max-train-transitions', '3'])
    train.main()
    generation, manifest = store.current()
    assert manifest['training_config'] == original | {'max_train_transitions': 3}
    assert (generation / 'history' / 'train_history_5').is_file()
