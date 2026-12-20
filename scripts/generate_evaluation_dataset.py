"""
CLI entry point for generating a held-out evaluation dataset with a random policy.

Usage:
    uv run python scripts/generate_evaluation_dataset.py
    uv run python scripts/generate_evaluation_dataset.py --num-frames 2000 --seed 7
"""
import argparse, os, sys
# Make the repo root (the parent of this script's directory) importable as the
# root for `src...` regardless of the caller's cwd.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from src.utils.evaluation_dataset import generate_evaluation_dataset # noqa: E402

def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate a hold-out evaluation dataset for a SpaceInvaders agent."
    )

    parser.add_argument("--output-path", type=str, default="results/evaluation_dataset",
        help="Output path where the evaluation dataset is going to be saved.")
    parser.add_argument("--num-frames", type=int, default=1000,
        help="Number of frames for the evaluation dataset.")
    parser.add_argument("--seed", type=int, default=42,
        help="Seed for random generators.")

    return parser.parse_args()

def main():
    args = parse_args()

    output_path = os.path.abspath(args.output_path)
    num_frames = args.num_frames
    seed = args.seed

    print(f"Generating evaluation dataset with {num_frames} frames and saving it to {output_path}...")
    generate_evaluation_dataset(num_frames, output_path, seed)

if __name__ == "__main__":
    main()