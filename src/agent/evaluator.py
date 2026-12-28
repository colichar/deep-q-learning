from contextlib import closing
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
import random

from PIL import Image
import torch
import itertools

from src.models.cnn import CNNModelPY
from src.utils.checkpoint_store import CheckpointStore
from src.utils.preprocessor import Preprocessor
from src.utils.space_invaders import make_space_invaders_env
from src.utils.evaluation_dataset import load_evaluation_dataset


@dataclass(frozen=True)
class EvaluationResult:
    scores: tuple[float, ...]
    mean_score: float
    epsilon: float
    seeds: tuple[int | None, ...]


def _validate_epsilon(epsilon):
    if type(epsilon) not in (int, float) or not isfinite(epsilon) or not 0.0 <= epsilon <= 1.0:
        raise ValueError('epsilon must be a finite number between 0 and 1')
    return float(epsilon)


def _resolve_episode_seeds(episodes, seeds):
    if episodes is None and seeds is None:
        raise ValueError('must provide episodes or seeds')
    if episodes is not None and (type(episodes) is not int or episodes < 1):
        raise ValueError('episodes must be an integer >= 1')
    if seeds is None:
        return (None,) * episodes
    if isinstance(seeds, (str, bytes)):
        raise ValueError('seeds must be an iterable of integers')
    resolved = tuple(seeds)
    if not resolved:
        raise ValueError('seeds must not be empty')
    if any(type(seed) is not int or not 0 <= seed < 2**32 for seed in resolved):
        raise ValueError('seeds must contain integers between 0 and 2**32 - 1')
    if episodes is not None and len(resolved) != episodes:
        raise ValueError('episodes must match the number of seeds')
    return resolved


def load_main_network(checkpoint_path):
    generation, _ = CheckpointStore(checkpoint_path).current()
    # Map on CPU so unused optimizer tensors are neither paged in nor copied to the GPU.
    checkpoint = torch.load(generation / 'model' / 'model.pth', map_location='cpu', mmap=True, weights_only=True)
    n_actions = checkpoint['model_state_dict']['fc2.weight'].shape[0]
    model = CNNModelPY(n_actions, optimizer=None)
    model.load_state_dict(checkpoint['model_state_dict'])
    return model.eval()


class Evaluator:
    def __init__(self, checkpoint_path):
        self.checkpoint_path = checkpoint_path

    @torch.inference_mode()
    def evaluate_rewards(self, episodes=None, output_dir='.', *, epsilon=0.0, seeds=None, save_gifs=False):
        """Play complete games and return raw full-game scores and their mean."""
        epsilon = _validate_epsilon(epsilon)
        episode_seeds = _resolve_episode_seeds(episodes, seeds)
        if type(save_gifs) is not bool:
            raise ValueError('save_gifs must be a boolean')

        preprocessor = Preprocessor()
        rewards = []
        with closing(make_space_invaders_env()) as env:
            model = load_main_network(self.checkpoint_path)
            n_actions = int(env.action_space.n)
            for episode, seed in enumerate(episode_seeds, start=1):
                # Isolate per-episode exploration from global RNG state and episode ordering.
                rng = random.Random(seed)
                state, _ = preprocessor.initialize_state(env, seed=seed)
                frames = [] if save_gifs else None
                reward = 0.0
                while True:
                    if epsilon > 0.0 and rng.random() < epsilon:
                        action = rng.randrange(n_actions)
                    else:
                        action = model.best_action(state.unsqueeze(0).to(model.device).float().div(255)).item()
                    obs, step_reward, terminated, truncated, info = preprocessor.step_with_skip(env, action)
                    if frames is not None:
                        frames.append(Image.fromarray(obs).resize((320, 420), Image.Resampling.BILINEAR))
                    reward += step_reward
                    if terminated or truncated or info.get('lives') == 0:
                        break
                    state, _ = preprocessor.new_state(obs, state)

                if frames:
                    output_path = Path(output_dir)
                    output_path.mkdir(parents=True, exist_ok=True)
                    frames[0].save(output_path / f'eval_{episode}_{reward}.gif', save_all=True,
                                   append_images=frames[1:], duration=100, loop=0)
                rewards.append(float(reward))
        return EvaluationResult(
            scores=tuple(rewards),
            mean_score=sum(rewards) / len(rewards),
            epsilon=epsilon,
            seeds=episode_seeds,
        )

    @torch.inference_mode()
    def evaluate_mean_max_Q_value(self, evaluation_dataset_path, batch_size=32):
        """Return the mean over states of the main network's maximum Q-value.

        Parameters:
        - evaluation_dataset_path (str or os.PathLike): ``.npz`` archive from
          ``generate_evaluation_dataset``.
        - batch_size (int): States per forward pass.

        States are reconstructed by ``load_evaluation_dataset``; each state
        contributes one max over actions, and the result averages those maxima
        over all states rather than over batches.
        """
        model = load_main_network(self.checkpoint_path)
        states = load_evaluation_dataset(evaluation_dataset_path)
        total = 0.0
        count = 0
        while batch := list(itertools.islice(states, batch_size)):
            scaled_batch = torch.stack(batch).to(model.device).float().div(255)
            max_Q = model.best_reward(scaled_batch)
            total += max_Q.sum().item()
            count += len(batch)

        return total / count
