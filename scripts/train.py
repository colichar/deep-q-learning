"""Train a Space Invaders agent from JSON settings and optional CLI overrides."""
import argparse
import json
import sys
from dataclasses import asdict, fields
from pathlib import Path
from uuid import uuid4

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.agent.agent import SpaceInvaderAgent
from src.utils.checkpoint_store import CheckpointStore
from src.utils.training_config import TrainingConfig

RESULTS = PROJECT_ROOT / 'results'


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, argument_default=argparse.SUPPRESS)
    parser.add_argument('--config', type=Path, help='JSON path, or a filename under results/inputs/.')
    parser.add_argument('--save-path', type=Path, help='Explicit checkpoint destination.')
    parser.add_argument('--resume-from', type=Path, help='Continue from a published checkpoint here.')
    parser.add_argument('--run-name', help='Fresh run directory name under results/outputs/.')
    parser.add_argument('--seed', type=int, help='Initial training seed (0 to 2**32 - 1), including parallel games.')
    parser.add_argument('--deterministic', action=argparse.BooleanOptionalAction,
                        help='Require deterministic PyTorch operations. Requires --seed or a seed in the config.')
    parser.add_argument('--optimizer', choices=['adam', 'rmsprop'])
    parser.add_argument('--double-dqn', action=argparse.BooleanOptionalAction, help='Enable or disable Double DQN.')
    parser.add_argument('--learning-rate', type=float)
    parser.add_argument('--discount', type=float)
    parser.add_argument('--memory-size', type=int, help='Total replay capacity across all environments.')
    parser.add_argument('--memory-warmup', type=int)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--num-envs', type=int)
    parser.add_argument('--max-train-transitions', type=int, help='Additional transitions for this session.')
    parser.add_argument('--update-main-freq', type=int)
    parser.add_argument('--update-target-freq', type=int)
    parser.add_argument('--log-freq', type=int)
    parser.add_argument('--average-loss-freq', type=int)
    parser.add_argument('--checkpoint-freq', type=int)
    parser.add_argument('--replay-checkpoint-freq', type=int, help='Defaults to the checkpoint interval.')
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument('--periodic-weights-freq', type=int,
                         help='Save main-network weights every N transitions (off by default).')
    weights.add_argument('--no-periodic-weights', dest='periodic_weights_freq', action='store_const', const=None,
                         help='Disable snapshots inherited from a config or checkpoint.')
    return parser.parse_args()


def resolve_config(config_path, source, overrides):
    saved = CheckpointStore(source).current()[1]['training_config'] if source else {}
    settings = {}
    if config_path is not None:
        if not config_path.is_absolute() and config_path.parent == Path('.'):
            config_path = RESULTS / 'inputs' / config_path
        with config_path.open() as file:
            settings = json.load(file)
        if not isinstance(settings, dict):
            raise ValueError(f'{config_path}: expected a JSON object')
        unknown = settings.keys() - {field.name for field in fields(TrainingConfig)}
        if unknown:
            raise ValueError(f'{config_path}: unknown training settings: {", ".join(sorted(unknown))}')
    config = TrainingConfig(**(saved | settings | overrides))
    if source:
        config.check_resume(saved)
    return config


def resolve_run_paths(source, save_path, run_name):
    source = source.resolve() if source else None
    destination = (save_path or source or RESULTS / 'outputs' / (run_name or f'checkpoint_{uuid4()}')).resolve()
    branched = source is not None and destination != source
    if branched and destination.is_relative_to(source):
        raise ValueError(f"Branch destination '{destination}' cannot be inside source checkpoint '{source}'.")
    if source is None or branched:
        if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
            raise ValueError(f"Checkpoint destination '{destination}' must be empty for a fresh or branched run.")
    return destination, branched


def main():
    args = vars(parse_args())
    source = args.pop('resume_from', None)
    save_path = args.pop('save_path', None)
    config = resolve_config(args.pop('config', None), source, args)
    destination, branched = resolve_run_paths(source, save_path, config.run_name)

    print(f'Checkpoint directory: {destination}')
    print(f"Seed: {config.seed if config.seed is not None else 'unset'} | "
          f"Deterministic PyTorch: {'on' if config.deterministic else 'off'} | Environments: {config.num_envs}")
    agent = SpaceInvaderAgent(**asdict(config), checkpoint_path=str(destination))
    try:
        print(f'Using device: {agent.device}')
        print(f"Using algorithm: {'Double DQN' if config.double_dqn else 'DQN'}")
        if source:
            agent.load(str(source))
            if branched:
                agent.save(str(destination))
        agent.train()
        agent.save(str(destination))
    finally:
        agent.close()


if __name__ == '__main__':
    try:
        main()
    except (ValueError, FileNotFoundError) as error:
        sys.exit(str(error))
