import random
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from PIL import Image

from scripts import evaluate
from src.agent.evaluator import EvaluationResult, Evaluator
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


class SeededEnv:
    action_space = type('Actions', (), {'n': 3})()

    def __init__(self):
        self.reset_seeds = []
        self.actions = []
        self.closed = False

    def reset(self, seed=None):
        self.reset_seeds.append(seed)
        self.rng = np.random.default_rng(seed)
        self.steps = 0
        return self.frame(), {}

    def frame(self):
        return np.full((210, 160, 3), self.steps, dtype=np.uint8)

    def step(self, action):
        self.steps += 1
        self.actions.append(action)
        reward = float(int(self.rng.integers(1, 5)) * (action + 1))
        done = self.steps == 6
        return self.frame(), reward, done, False, {'lives': 0 if done else 1}

    def close(self):
        self.closed = True


def publish_constant_model(path, bias=(0., 0., 1.)):
    model = CNNModelPY(len(bias), device=torch.device('cpu'))
    with torch.no_grad():
        model.fc2.weight.zero_()
        model.fc2.bias.copy_(torch.tensor(bias))
    CheckpointStore(path).publish({'num_envs': 4}, lambda gen: model.save_model(str(gen / 'model')))


def test_evaluates_published_main_weights_in_one_env(tmp_path, monkeypatch):
    publish_constant_model(tmp_path)

    env = TwoGames()
    factory = Mock(return_value=env)
    monkeypatch.setattr('src.agent.evaluator.make_space_invaders_env', factory)
    for cls in ('src.models.cnn.Adam', 'src.models.cnn.RMSprop', 'src.utils.replay_memory.VectorizedReplayMemory',
                'gymnasium.vector.SyncVectorEnv', 'gymnasium.vector.AsyncVectorEnv'):
        monkeypatch.setattr(f'{cls}.__init__', Mock(side_effect=AssertionError(f'unexpected {cls}')))

    result = Evaluator(tmp_path).evaluate_rewards(2, tmp_path, save_gifs=True)
    assert result == EvaluationResult(scores=(10.0, 10.0), mean_score=10.0, epsilon=0.0, seeds=(None, None))

    factory.assert_called_once_with()
    assert env.closed
    for episode in (1, 2):
        with Image.open(tmp_path / f'eval_{episode}_10.0.gif') as gif:
            assert gif.n_frames == 2  # five raw frames, held action repeated up to four times
            assert gif.size == (320, 420)


def test_seeded_evaluation_is_reproducible_and_isolated_from_global_rng(tmp_path, monkeypatch):
    publish_constant_model(tmp_path)
    envs = []

    def make_env():
        env = SeededEnv()
        envs.append(env)
        return env

    monkeypatch.setattr('src.agent.evaluator.make_space_invaders_env', make_env)

    random.seed(12345)
    np.random.seed(67890)
    py_state_before = random.getstate()
    np_state_before = np.random.get_state()

    first = Evaluator(tmp_path).evaluate_rewards(epsilon=0.5, seeds=[11, 22, 33])
    second = Evaluator(tmp_path).evaluate_rewards(epsilon=0.5, seeds=[11, 22, 33])
    single = Evaluator(tmp_path).evaluate_rewards(epsilon=0.5, seeds=[22])

    assert random.getstate() == py_state_before
    np_state_after = np.random.get_state()
    assert np_state_after[0] == np_state_before[0]
    np.testing.assert_array_equal(np_state_after[1], np_state_before[1])
    assert np_state_after[2:] == np_state_before[2:]

    assert first == second
    assert first.seeds == (11, 22, 33)
    assert first.epsilon == 0.5
    assert len(set(first.scores)) > 1
    assert first.mean_score == pytest.approx(sum(first.scores) / len(first.scores))
    assert single.scores == (first.scores[1],)
    assert envs[0].reset_seeds == [11, 22, 33]
    assert envs[1].reset_seeds == [11, 22, 33]
    assert envs[2].reset_seeds == [22]
    assert all(env.closed for env in envs)


def test_gif_recording_can_be_disabled_without_capturing_frames_or_changing_scores(tmp_path, monkeypatch):
    publish_constant_model(tmp_path)
    monkeypatch.setattr('src.agent.evaluator.make_space_invaders_env', SeededEnv)

    gif_dir = tmp_path / 'gifs'
    with_gifs = Evaluator(tmp_path).evaluate_rewards(output_dir=gif_dir, epsilon=0.5, seeds=[5, 9], save_gifs=True)
    for episode, score in enumerate(with_gifs.scores, start=1):
        assert (gif_dir / f'eval_{episode}_{score}.gif').is_file()

    monkeypatch.setattr('src.agent.evaluator.Image.fromarray', Mock(side_effect=AssertionError('unexpected frame capture')))
    unused_dir = tmp_path / 'no_gifs'
    without_gifs = Evaluator(tmp_path).evaluate_rewards(output_dir=unused_dir, epsilon=0.5, seeds=[5, 9], save_gifs=False)

    assert without_gifs == with_gifs
    assert not unused_dir.exists()


def test_epsilon_extremes_control_greedy_vs_random_actions(tmp_path, monkeypatch):
    model = Mock(device=torch.device('cpu'))
    model.best_action.return_value = torch.tensor([2])
    monkeypatch.setattr('src.agent.evaluator.load_main_network', lambda path: model)

    greedy_env = SeededEnv()
    monkeypatch.setattr('src.agent.evaluator.make_space_invaders_env', lambda: greedy_env)
    Evaluator(tmp_path).evaluate_rewards(epsilon=0.0, seeds=[7])
    assert set(greedy_env.actions) == {2}
    assert model.best_action.call_count > 0

    model.best_action.reset_mock()
    random_env = SeededEnv()
    monkeypatch.setattr('src.agent.evaluator.make_space_invaders_env', lambda: random_env)
    Evaluator(tmp_path).evaluate_rewards(epsilon=1.0, seeds=[7])
    assert all(0 <= action < random_env.action_space.n for action in random_env.actions)
    model.best_action.assert_not_called()


@pytest.mark.parametrize('kwargs', [
    {'episodes': None, 'seeds': None},
    {'episodes': 0},
    {'episodes': -1},
    {'episodes': True},
    {'episodes': 2, 'seeds': [1]},
    {'seeds': []},
    {'seeds': '12'},
    {'seeds': [-1]},
    {'seeds': [2**32]},
    {'seeds': [True]},
    {'episodes': 1, 'epsilon': -0.1},
    {'episodes': 1, 'epsilon': 1.1},
    {'episodes': 1, 'epsilon': float('nan')},
    {'episodes': 1, 'epsilon': True},
    {'episodes': 1, 'save_gifs': 1},
])
def test_evaluate_rewards_rejects_invalid_arguments_before_creating_env(tmp_path, monkeypatch, kwargs):
    factory = Mock(side_effect=AssertionError('env should not be created'))
    monkeypatch.setattr('src.agent.evaluator.make_space_invaders_env', factory)

    with pytest.raises(ValueError):
        Evaluator(tmp_path).evaluate_rewards(**kwargs)

    factory.assert_not_called()


def test_closes_env_if_checkpoint_load_fails(tmp_path, monkeypatch):
    env = TwoGames()
    monkeypatch.setattr('src.agent.evaluator.make_space_invaders_env', lambda: env)
    with pytest.raises(FileNotFoundError, match='current.json'):
        Evaluator(tmp_path).evaluate_rewards(1)
    assert env.closed


def test_cli_defaults_and_flags(tmp_path, monkeypatch, capsys):
    assert evaluate.parse_args([]) == evaluate.parse_args(['--epsilon', '0.0', '--no-save-gifs'])
    default_args = evaluate.parse_args([])
    assert default_args.episodes is None
    assert default_args.seeds is None
    assert default_args.epsilon == 0.0
    assert default_args.save_gifs is False

    evaluator = Mock()
    evaluator.evaluate_rewards.return_value = EvaluationResult(
        scores=(12.0, 20.0), mean_score=16.0, epsilon=0.05, seeds=(7, 13)
    )
    evaluator_cls = Mock(return_value=evaluator)
    monkeypatch.setattr(evaluate, 'Evaluator', evaluator_cls)

    evaluate.main(['--checkpoint', str(tmp_path), '--seeds', '7', '13', '--epsilon', '0.05'])
    evaluator_cls.assert_called_once_with(str(tmp_path))
    evaluator.evaluate_rewards.assert_called_once_with(
        episodes=None,
        output_dir=evaluate.REPO_ROOT,
        epsilon=0.05,
        seeds=[7, 13],
        save_gifs=False,
    )
    output = capsys.readouterr().out
    assert 'Episode 1 (seed=7): score 12.0' in output
    assert 'Episode 2 (seed=13): score 20.0' in output
    assert 'Mean score: 16.0' in output
    assert '.gif' not in output

    gif_dir = tmp_path / 'gifs'
    evaluator.evaluate_rewards.reset_mock()
    evaluator.evaluate_rewards.return_value = EvaluationResult(
        scores=(12.0, 20.0), mean_score=16.0, epsilon=0.0, seeds=(None, None)
    )
    evaluate.main(['--checkpoint', str(tmp_path), '--episodes', '2', '--save-gifs', '--output-dir', str(gif_dir)])
    evaluator.evaluate_rewards.assert_called_once_with(
        episodes=2,
        output_dir=str(gif_dir),
        epsilon=0.0,
        seeds=None,
        save_gifs=True,
    )
    gif_output = capsys.readouterr().out
    assert 'eval_1_12.0.gif' in gif_output
    assert 'eval_2_20.0.gif' in gif_output

    evaluator.evaluate_rewards.reset_mock()
    evaluate.main(['--checkpoint', str(tmp_path), '--no-save-gifs'])
    assert evaluator.evaluate_rewards.call_args.kwargs['episodes'] == 5
    assert evaluator.evaluate_rewards.call_args.kwargs['save_gifs'] is False


def write_states_dataset(path, n_frames):
    np.savez(path, frames=np.zeros((n_frames, 84, 84), dtype=np.uint8), boundary=np.zeros(n_frames, dtype=bool))


def test_mean_max_q_value_averages_over_states(tmp_path, monkeypatch):
    model = Mock(device=torch.device('cpu'))
    model.best_reward.side_effect = [torch.tensor([1., 2.]), torch.tensor([3.])]
    monkeypatch.setattr('src.agent.evaluator.load_main_network', lambda path: model)
    dataset = tmp_path / 'states.npz'
    write_states_dataset(dataset, 6)

    # Three states in batches of two and one; batch means would give 2.25.
    assert Evaluator(tmp_path).evaluate_mean_max_Q_value(dataset, batch_size=2) == 2.0
    assert [call.args[0].shape for call in model.best_reward.call_args_list] == [(2, 4, 84, 84), (1, 4, 84, 84)]


def test_mean_max_q_value_uses_published_weights(tmp_path):
    model = CNNModelPY(3, device=torch.device('cpu'))
    with torch.no_grad():
        model.fc2.weight.zero_()
        model.fc2.bias.copy_(torch.tensor([1., 2., 3.]))
    CheckpointStore(tmp_path).publish({'num_envs': 4}, lambda gen: model.save_model(str(gen / 'model')))
    dataset = tmp_path / 'states.npz'
    write_states_dataset(dataset, 6)

    assert Evaluator(tmp_path).evaluate_mean_max_Q_value(dataset) == 3.0
