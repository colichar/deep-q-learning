# Deep-Q-Learning

## Training Results Preview

The agent was trained on a local setup with a RTX-4070 Ti Super. It was
trained with a single gymnasium environment for 50M frames (~12.5 hours) and
in it's last 1M frames completed ~500 episode with an average reward of ~1970 points.

The model is available on [Hugging Face](https://huggingface.co/greensmuzi/space-invaders-dqn)

<p align="center">
  <img src="./images/result-50M-frames.gif" alt="dql"/>
</p>

## Setup

Requirements:
- Python 3.12 or higher
- uv

To install the dependencies run one of the following commands

```
uv sync --extra cpu     # CPU-only machine (~200MB)
uv sync --extra cuda    # machine with an NVIDIA GPU (resolves torch+cu126)
```

**Note:** Always pass `--extra cpu` or `--extra cuda`. Otherwise torch/torchvision wont be installed or it will be uninstalled.

In order to simulate Space Invaers, `ale-py` needs the Space Invaders ROM, which isn't bundled — fetch it once per machine with:

```
uv run AutoROM --accept-license -y
```

This downloads to `.venv/lib/python3.12/site-packages/ale_py/roms/` and only needs to be re-run if `.venv` is recreated.

## Play against the DQN

Play Space Invaders side-by-side against the trained DQN agent.

```bash
uv run python scripts/play.py
```

The trained model is downloaded automatically from Hugging Face on first launch and cached locally.

**Controls:** ← / → to move, Space to fire, R to restart, Esc to quit.

## Train your own Agent

`scripts/train.py` is the entry point for starting a training run:

```
uv run python scripts/train.py --config example.json
```

This loads `results/inputs/example.json` and writes checkpoints to `results/outputs/example/`.
Place experiment JSON files in `results/inputs/` or pass a path to `--config`. Use the training
flag names below with underscores instead of hyphens as JSON keys. Omitted settings use the CLI
defaults; explicit flags override the JSON. `--config`, `--resume-from`, and `--save-path` are CLI-only.
With no config or overrides, training uses the [DeepMind (2015)](https://www.nature.com/articles/nature14236/) defaults. Run
```
uv run python scripts/train.py --help
```
to see this same list from the CLI.

| Flag | Default | Description |
| --- | --- | --- |
| `--run-name` | `None` | Optional directory name for a fresh run under `results/outputs/`. |
| `--seed` | `None` | Seed model initialization, exploration, replay sampling and the first reset of each game (worker *i* uses seed + *i*). |
| `--deterministic` | `False` | With a seed, require deterministic PyTorch operations. May reduce GPU throughput. |
| `--learning-rate` | `0.00025` | Learning rate for the main model's optimizer. |
| `--double-dqn` | `False` | Enable Double DQN. Use `--no-double-dqn` to override a JSON `true` for a fresh run. |
| `--optimizer` | `rmsprop` | `adam` or `rmsprop`. `rmsprop` uses the paper's *centered* RMSProp (`alpha=0.95`, `eps=0.01`, `centered=True`). Must match the checkpoint's optimizer when using `--resume-from` — Adam's and RMSProp's saved optimizer state aren't interchangeable. |
| `--memory-size` | `1000000` | Number of frames the replay memory ring buffer holds. Must match the checkpoint's size when using `--resume-from` — validated against the saved buffer's shape and the load fails otherwise. |
| `--memory-warmup` | `50000` | Number of replay frames to collect before training/logging starts. |
| `--batch-size` | `32` | Number of transitions sampled from replay memory per update step. |
| `--max-train-transitions` | `60000` | Additional collected transitions to train for in this session. A run resumed at transition 2,000,000 with `--max-train-transitions 2000000` targets transition 4,000,000. |
| `--update-main-freq` | `4` | Run one sequential optimizer update per N collected transitions after warmup. A vector tick may trigger multiple updates. |
| `--update-target-freq` | `10000` | Sync the target model's weights from the main model every N collected transitions. |
| `--log-freq` | `10000` | Print a training progress line every N collected transitions. |
| `--average-loss-freq` | `400` | Average and record losses every N collected transitions. |
| `--discount` | `0.99` | Discount factor (gamma) used in the Q-learning target. |
| `--num-envs` | `1` | Number of parallel ALE sub-envs to train against. `1` uses a `SyncVectorEnv` (single-env behavior); `>1` uses a subprocess-based `AsyncVectorEnv`. `--memory-size` is split evenly across sub-envs, not multiplied by N. Must match the checkpoint's saved `num_envs` when resuming. |
| `--resume-from` | `None` | Path to a checkpoint directory with a published `current.json` generation. Old checkpoint layouts are not supported. |
| `--save-path` | `--resume-from` when resuming; otherwise `results/outputs/<run_name>` or `results/outputs/checkpoint_<uuid>` | Checkpoint destination. A fresh or branched run requires a new or empty directory. |
| `--checkpoint-freq` | `25000` | Save a checkpoint to `--save-path` every N collected transitions. |
| `--replay-checkpoint-freq` | `None` (defaults to `--checkpoint-freq`) | Save the replay memory buffer (the expensive part of a checkpoint) every N collected transitions, independently of `--checkpoint-freq`. Must be a multiple of `--checkpoint-freq`. Set higher than `--checkpoint-freq` to checkpoint model/history often while writing the multi-GB replay buffer less often. |

To continue the example for another 1000 transitions, run:

```sh
uv run python scripts/train.py --resume-from results/outputs/example --max-train-transitions 1000
```

Each published generation's `manifest.json` contains the resolved `training_config`. Resume loads these
settings without the input JSON and rejects changes to training hyperparameters, including the algorithm
and optimizer. Session budget, logging, and checkpoint intervals may change. Saves go back to the source directory unless
you pass a different `--save-path` to branch into an empty directory. A branch also writes its
own replay snapshot before training begins, which requires disk space alongside the source.
Training writes `episodes.csv` and `losses.csv` under `<save-path>/metrics/`. Each published
checkpoint records how many rows of each CSV belong to it. On resume,
rows written after that checkpoint are trimmed via atomic file replacement; a branch copies
only committed rows and leaves the source CSVs untouched. If a CSV has fewer rows than the
checkpoint records, resume fails rather than silently inventing missing metrics. When moving
a checkpoint, keep its `metrics/` directory with it.

### Reproducible experiments

Set `"seed": 42` and `"deterministic": true` in the input JSON (or pass `--seed 42 --deterministic`).
Fresh uninterrupted runs with the same settings are expected to produce identical training results on the
same hardware and software stack. Checkpoints save the learner's Python, NumPy and PyTorch random states,
so loading one continues those random sequences. The games start fresh on resume; for comparable research
runs, restart a failed experiment from its original config.

### Double DQN

Enable Double DQN with:

```bash
uv run python scripts/train.py --double-dqn
```

In Python, use `SpaceInvaderAgent(double_dqn=True)`. Vanilla DQN is the default.
DQN uses the target network's maximum next-state Q-value; Double DQN selects the
next action with the main network and evaluates it with the target network. This
adds one main-network forward pass per training update.

## Evaluate a checkpoint

```sh
uv run python scripts/evaluate.py --checkpoint results/outputs/example --seeds 1 2 3 --epsilon 0.05
```

Pass the checkpoint directory containing `current.json`. The evaluator uses the published main
network to play one full game per seed (or `--episodes`, defaulting to 5), using an isolated
per-episode RNG for epsilon-greedy action selection (`--epsilon`, default `0.0`). It prints each
episode's raw score and their mean. GIF recording is disabled by default; pass `--save-gifs`
(and optionally `--output-dir`) to write `eval_<episode>_<score>.gif` files.

## Tests

Tests live in `tests/` and run with `pytest`:

```
uv run pytest                    # run everything
uv run pytest tests/unit         # unit tests only (fast, no ALE env)
uv run pytest tests/integration  # integration tests only (real ALE env, small training run)
```

## References
- [Playing Atari with Deep Reinforcment Learning, V. Mnih et al (2013)](https://arxiv.org/pdf/1312.5602.pdf)
- [Human-level control through deep reinforcement learning, V. Mnih et al (2015)](https://www.nature.com/articles/nature14236/)

## License
[MIT](./LICENSE)
