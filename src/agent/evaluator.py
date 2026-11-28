from contextlib import closing
from pathlib import Path

from PIL import Image
import torch

from src.models.cnn import CNNModelPY
from src.utils.checkpoint_store import CheckpointStore
from src.utils.preprocessor import Preprocessor
from src.utils.space_invaders import make_space_invaders_env


def load_main_network(checkpoint_path, n_actions):
    generation, _ = CheckpointStore(checkpoint_path).current()
    # Map on CPU so unused optimizer tensors are neither paged in nor copied to the GPU.
    checkpoint = torch.load(generation / 'model' / 'model.pth', map_location='cpu', mmap=True, weights_only=True)
    model = CNNModelPY(n_actions, optimizer=None)
    model.load_state_dict(checkpoint['model_state_dict'])
    return model.eval()


class Evaluator:
    def __init__(self, checkpoint_path):
        self.checkpoint_path = checkpoint_path

    @torch.inference_mode()
    def evaluate(self, episodes, output_dir='.'):
        """Play complete games, saving one GIF and returning one raw reward per game."""
        preprocessor = Preprocessor()
        rewards = []
        with closing(make_space_invaders_env()) as env:
            model = load_main_network(self.checkpoint_path, env.action_space.n)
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
