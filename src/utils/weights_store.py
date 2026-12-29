import json
import math
import os
import shutil
from numbers import Real
from pathlib import Path
from tempfile import TemporaryDirectory

import torch


DEFAULT_METRIC = "mean_raw_full_game_score"


def _check_transitions(completed_transitions):
    if type(completed_transitions) is not int or completed_transitions < 0:
        raise ValueError("completed_transitions must be a non-negative integer")


def validate_evaluation(evaluation_score, completed_transitions):
    if (not isinstance(evaluation_score, Real) or isinstance(evaluation_score, bool)
            or not math.isfinite(evaluation_score)):
        raise ValueError("evaluation_score must be a finite number")
    _check_transitions(completed_transitions)


def resolve_model_path(path: Path) -> Path:
    directory = path.parent if path.name == "model.pth" else path
    if directory.name == "best" and directory.parent.name == "weights" and not directory.exists():
        return WeightsStore(directory.parent.parent).published_best() / "model.pth"
    if path.is_dir() and (path / "model.pth").is_file():
        return path / "model.pth"
    return path


class WeightsStore:
    def __init__(self, root_path):
        self.path = Path(root_path) / "weights"
        self.best = self.path / "best"
        self.snapshots = self.path / "snapshots"
        self._previous = self.path / ".previous-best"

    def published_best(self) -> Path:
        # A process may have stopped between the two directory renames.
        if not self.best.exists() and self._previous.exists():
            return self._previous
        return self.best

    def best_metadata(self) -> dict | None:
        published = self.published_best()
        if not published.exists():
            return None
        with (published / "metadata.json").open() as file:
            return json.load(file)

    def _publish_best(self, metadata, write_model):
        self.path.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.path) as temp:
            staged = Path(temp) / "best"
            staged.mkdir()
            write_model(staged / "model.pth")
            with (staged / "metadata.json").open("w") as file:
                json.dump(metadata, file, allow_nan=False)

            # Two independent file replacements could pair a new score with old weights.
            if self.best.exists():
                if self._previous.exists():
                    shutil.rmtree(self._previous)
                os.replace(self.best, self._previous)
            try:
                os.replace(staged, self.best)
            except BaseException:
                if self._previous.exists():
                    self._previous.rename(self.best)
                raise
            if self._previous.exists():
                shutil.rmtree(self._previous, ignore_errors=True)

    def record_best(self, state_dict, evaluation_score, completed_transitions, metric=DEFAULT_METRIC) -> bool:
        validate_evaluation(evaluation_score, completed_transitions)
        best = self.best_metadata()
        if best is not None and evaluation_score <= best["evaluation_score"]:
            return False
        metadata = {
            "evaluation_score": float(evaluation_score),
            "completed_transitions": completed_transitions,
            "metric": metric,
        }
        self._publish_best(metadata, lambda path: torch.save(state_dict, path))
        return True

    def copy_best_to(self, destination):
        target = destination if isinstance(destination, WeightsStore) else WeightsStore(destination)
        metadata = self.best_metadata()
        if metadata is None or self.path.resolve() == target.path.resolve():
            return
        existing = target.best_metadata()
        if existing is None or metadata["evaluation_score"] > existing["evaluation_score"]:
            target._publish_best(metadata, lambda path: shutil.copyfile(self.published_best() / "model.pth", path))

    def save_snapshot(self, state_dict, completed_transitions) -> Path:
        _check_transitions(completed_transitions)
        self.snapshots.mkdir(parents=True, exist_ok=True)
        path = self.snapshots / f"weights_{completed_transitions}.pth"
        with TemporaryDirectory(dir=self.snapshots) as temp:
            staged = Path(temp) / path.name
            torch.save(state_dict, staged)
            os.replace(staged, path)
        return path

    def list_snapshots(self) -> list[Path]:
        return sorted(self.snapshots.glob("weights_*.pth"), key=lambda path: int(path.stem.split("_")[1]))
