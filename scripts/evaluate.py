"""
CLI entry point for watching a trained SpaceInvaderAgent play, saving each episode as a gif.

Usage:
    uv run python scripts/evaluate.py
    uv run python scripts/evaluate.py --checkpoint scripts/output-rmsprop --episodes 3
"""
import argparse
import os
import sys

# Make the repo root (the parent of this script's directory) importable as the
# root for `src...` regardless of the caller's cwd.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from src.agent.evaluator import Evaluator  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(
        description="Load a trained SpaceInvaderAgent checkpoint and record its gameplay as gifs."
    )

    parser.add_argument("--checkpoint", type=str, default="scripts/output",
                         help="Checkpoint directory containing the published current.json.")
    parser.add_argument("--episodes", type=int, default=5,
                         help="Number of episodes to play and save as gifs.")

    return parser.parse_args()


def main():
    args = parse_args()

    checkpoint_path = os.path.abspath(args.checkpoint)

    print(f"Playing {args.episodes} episode(s) from {checkpoint_path}...")
    rewards = Evaluator(checkpoint_path).evaluate_rewards(args.episodes, output_dir=REPO_ROOT)

    for i, reward in enumerate(rewards, start=1):
        print(f"Episode {i}: reward {reward} -> eval_{i}_{reward}.gif")


if __name__ == "__main__":
    main()
