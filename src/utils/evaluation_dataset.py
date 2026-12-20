import os, random, numpy as np, torch
from uuid import uuid4
from src.utils.space_invaders import make_space_invaders_training_env
from src.utils.preprocessor import Preprocessor

def generate_evaluation_dataset(max_eval_frames, path, seed=42):
    """Save held-out Space Invaders frames collected under a uniform random policy.

    Parameters:
    - max_eval_frames (int): Number of processed observations to store, including
      reset observations. Each action-repeat step contributes one frame.
    - path (str or os.PathLike): Output directory, created if needed. Each call
      writes a new ``eval_dataset_<dataset_id>.npz`` and returns None.
    - seed (int): Seed for action sampling and the initial environment reset.
      Later resets continue the environment's random sequence.

    The archive stores individual 84x84 uint8 images in chronological order.
    ``boundary[i]`` means history ends after ``frames[i]``: a four-frame state
    must not span that boundary. Life loss, termination, and truncation all mark
    a boundary; only termination and truncation trigger an environment reset.
    The archive also records ``dataset_id``, ``env_id``, ``seed``, ``policy``,
    and ``frame_count`` so evaluations can identify the data they used.
    """
    preprocessor = Preprocessor()
    random_generator = random.Random(seed)

    gym_env = make_space_invaders_training_env()
    env_id = gym_env.spec.id
    frames = []
    boundary = []
    needs_reset = True
    for i in range(max_eval_frames):
        if needs_reset:
            frame, info = gym_env.reset(seed=seed if i == 0 else None)
            needs_reset = False
            is_boundary = False
        else:
            action = random_generator.randrange(gym_env.action_space.n)
            frame, _, terminated, truncated, info = gym_env.step(action)
            needs_reset = terminated or truncated
            is_boundary = needs_reset or info["lives"] < prev_lives

        prev_lives = info["lives"]
        frames.append(preprocessor.preprocess_frame(frame).squeeze(0))
        boundary.append(is_boundary)

    gym_env.close()
    
    if not os.path.exists(path):
        os.makedirs(path)

    dataset_id = uuid4().hex

    final_path = os.path.join(path, f"eval_dataset_{dataset_id}.npz")
    np.savez(
        final_path,
        frames=frames,
        boundary=boundary,
        dataset_id=dataset_id,
        env_id=env_id,
        seed=seed,
        policy="uniform_random",
        frame_count=len(frames),
    )

def load_evaluation_dataset(path):
    """Yield overlapping four-frame states from a held-out dataset in chronological order.

    Parameters:
    - path (str or os.PathLike): The ``.npz`` file written by ``generate_evaluation_dataset``.

    Yields:
    - torch.Tensor: Four consecutive uint8 frames, oldest first, with shape
      ``(4, 84, 84)``. Only complete windows are used, without reset padding.
      A boundary flag on any of the four frames excludes the entire window.
    """
    with np.load(path, allow_pickle=False) as evaluation_dataset:
        frames = evaluation_dataset["frames"]
        boundary = evaluation_dataset["boundary"]

        for pointer in range(len(frames) - 3):
            if boundary[pointer:pointer+4].any():
                continue
            
            state = torch.from_numpy(frames[pointer:pointer+4])

            yield state

    

        

