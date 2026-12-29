from contextlib import closing
from pathlib import Path

from PIL import Image
import torch
import itertools

from src.models.cnn import CNNModelPY
from src.utils.checkpoint_store import CheckpointStore
from src.utils.weights_store import resolve_model_path
from src.utils.preprocessor import Preprocessor
from src.utils.space_invaders import make_space_invaders_env
from src.utils.evaluation_dataset import load_evaluation_dataset


def load_main_network(checkpoint_path):
    path = resolve_model_path(Path(checkpoint_path))
    if path.is_dir():
        generation, _ = CheckpointStore(path).current()
        path = generation / 'model' / 'model.pth'
    # Map on CPU so unused optimizer tensors are neither paged in nor copied to the GPU.
    checkpoint = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
    weights = checkpoint.get('model_state_dict', checkpoint)
    model = CNNModelPY(weights['fc2.weight'].shape[0], optimizer=None)
    model.load_state_dict(weights)
    return model.eval()


class Evaluator:
    def __init__(self, checkpoint_path):
        self.checkpoint_path = checkpoint_path

    @torch.inference_mode()
    def evaluate_rewards(self, episodes, output_dir='.'):
        """Play complete games, saving one GIF and returning one raw reward per game."""
        preprocessor = Preprocessor()
        rewards = []
        with closing(make_space_invaders_env()) as env:
            model = load_main_network(self.checkpoint_path)
            for episode in range(1, episodes + 1):
                state, _ = preprocessor.initialize_state(env)
                frames = []
                reward = 0.0
                while True:
                    action = model.best_action(state.unsqueeze(0).to(model.device).float().div(255)).item()
                    obs, step_reward, terminated, truncated, info = preprocessor.step_with_skip(env, action)
                    frames.append(Image.fromarray(obs).resize((320, 420), Image.Resampling.BILINEAR))
                    reward += step_reward
                    if terminated or truncated or info.get('lives') == 0:
                        break
                    state, _ = preprocessor.new_state(obs, state)

                frames[0].save(Path(output_dir) / f'eval_{episode}_{reward}.gif', save_all=True,
                               append_images=frames[1:], duration=100, loop=0)
                rewards.append(reward)
        return rewards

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
