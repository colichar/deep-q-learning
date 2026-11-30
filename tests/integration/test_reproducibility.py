import numpy as np
import pytest
import torch

from src.agent.agent import SpaceInvaderAgent
from src.utils.replay_memory import ReplayMemory


@pytest.mark.integration
@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='requires CUDA'))])
def test_seeded_parallel_training_repeats_actions_samples_and_weights(monkeypatch, device):
    monkeypatch.setattr('src.agent.agent.is_available', lambda: device == 'cuda')
    valid_index = ReplayMemory._valid_index
    samples = []

    def trace_valid_index(buffer, index):
        if valid_index(buffer, index):
            samples.append(index)
            return True
        return False

    monkeypatch.setattr(ReplayMemory, '_valid_index', trace_valid_index)

    def run():
        agent = SpaceInvaderAgent(num_envs=2, seed=42, deterministic=True, memory_size=128,
                                  batch_size=4, max_train_transitions=40, memory_warmup=20)
        try:
            assert torch.are_deterministic_algorithms_enabled()
            samples.clear()
            agent.train()
            assert samples and agent.losses
            actions = [buf.actions[:buf.count].copy() for buf in agent.ReplayMemory.buffers]
            return actions, samples.copy(), agent.MainModel.state_dict()
        finally:
            agent.close()

    first_actions, first_samples, first_weights = run()
    actions, samples_again, weights = run()
    np.testing.assert_array_equal(actions, first_actions)
    assert samples_again == first_samples
    torch.testing.assert_close(weights, first_weights, rtol=0, atol=0)
