"""
CLI entry point for evaluating a trained SpaceInvaderAgent checkpoint over full games.

Usage:
    uv run python scripts/evaluate.py
    uv run python scripts/evaluate.py --checkpoint scripts/output --seeds 1 2 3 --epsilon 0.05
    uv run python scripts/evaluate.py --checkpoint scripts/output --episodes 3 --save-gifs
"""
import argparse
import os
import sys

# Make the repo root (the parent of this script's directory) importable as the
# root for `src...` regardless of the caller's cwd.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from src.agent.evaluator import Evaluator  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Load a trained SpaceInvaderAgent checkpoint and report full-game scores."
    )

    parser.add_argument("--checkpoint", type=str, default="scripts/output",
                         help="Checkpoint directory containing the published current.json.")
    parser.add_argument("--episodes", type=int, default=None,
                         help="Number of episodes to play (defaults to 5 when --seeds is omitted).")
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                         help="Episode seeds (0 to 2**32 - 1), one per episode, for reproducible evaluation.")
    parser.add_argument("--epsilon", type=float, default=0.0,
                         help="Exploration probability for epsilon-greedy action selection (0.0 to 1.0).")
    parser.add_argument("--save-gifs", action=argparse.BooleanOptionalAction, default=False,
                         help="Save one GIF per episode (disabled by default).")
    parser.add_argument("--output-dir", type=str, default=REPO_ROOT,
                         help="Directory for saved GIFs when --save-gifs is enabled.")

    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    episodes = 5 if args.episodes is None and args.seeds is None else args.episodes

    checkpoint_path = os.path.abspath(args.checkpoint)
    output_dir = os.path.abspath(args.output_dir)

    count = len(args.seeds) if args.seeds is not None else episodes
    print(f"Playing {count} episode(s) from {checkpoint_path} (epsilon={args.epsilon})...")
    result = Evaluator(checkpoint_path).evaluate_rewards(
        episodes=episodes,
        output_dir=output_dir,
        epsilon=args.epsilon,
        seeds=args.seeds,
        save_gifs=args.save_gifs,
    )

    for i, (score, seed) in enumerate(zip(result.scores, result.seeds), start=1):
        seed_label = f" (seed={seed})" if seed is not None else ""
        gif_label = f" -> eval_{i}_{score}.gif" if args.save_gifs else ""
        print(f"Episode {i}{seed_label}: score {score}{gif_label}")
    print(f"Mean score: {result.mean_score}")


if __name__ == "__main__":
    main()
