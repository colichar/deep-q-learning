import json
import os
import re
import shutil
from pathlib import Path
from uuid import uuid4


_MANAGED_NAME = re.compile(r"[0-9a-f]{32}\Z")


class CheckpointStore:
    """Publish and resolve immutable checkpoint generations under one root."""

    def __init__(self, path):
        """Set the checkpoint root and its managed paths."""
        self.path = Path(path)
        self.generations = self.path / "generations"
        self.replays = self.path / "replay_snapshots"
        self.pointer = self.path / "current.json"

    def current(self):
        """Return the published generation directory and its manifest."""
        with self.pointer.open() as file:
            generation_id = json.load(file)["generation"]
        generation = self.generations / generation_id
        with (generation / "manifest.json").open() as file:
            manifest = json.load(file)
        return generation, manifest

    def _check_replay(self, replay, num_envs):
        """Require every environment's replay shard before publication."""
        for env in range(num_envs):
            shard = replay / f"env_{env}" / "replay_memory.npz"
            if not shard.is_file():
                raise FileNotFoundError(f"Replay snapshot is missing shard '{shard}'.")

    def publish(self, metadata, write_components, write_replay=None):
        """Write under unique IDs, then publish with an atomic pointer swap."""
        self.generations.mkdir(parents=True, exist_ok=True)
        self.replays.mkdir(parents=True, exist_ok=True)

        # Reuse the last published replay when its independent save cadence is not due.
        if write_replay is None and self.pointer.exists():
            _, previous = self.current()
            replay_id = previous["replay_snapshot"]
            if replay_id is not None:
                if previous["num_envs"] != metadata["num_envs"]:
                    raise ValueError("Cannot reuse replay snapshot with a different num_envs.")
                self._check_replay(self.replays / replay_id, metadata["num_envs"])
        else:
            replay_id = None

        generation_id = uuid4().hex
        # Unique IDs keep interrupted writes separate from the published snapshot.
        if write_replay is not None:
            replay_id = generation_id
            replay = self.replays / replay_id
            write_replay(replay)
            self._check_replay(replay, metadata["num_envs"])

        # An incomplete generation is harmless until current.json references it.
        generation = self.generations / generation_id
        generation.mkdir()
        write_components(generation)
        with (generation / "manifest.json").open("w") as file:
            json.dump({**metadata, "replay_snapshot": replay_id}, file)

        # Only the pointer swap makes this complete generation loadable.
        staging_pointer = self.path / f".current-{generation_id}.json"
        with staging_pointer.open("w") as file:
            json.dump({"generation": generation_id}, file)
        os.replace(staging_pointer, self.pointer)

        # Deleting old data before publication would strand the previous checkpoint.
        self.cleanup(generation_id, replay_id)

    def cleanup(self, generation_id, replay_id):
        """Remove obsolete managed data while retaining the published replay reference."""
        for directory, keep in ((self.generations, generation_id), (self.replays, replay_id)):
            for child in directory.iterdir():
                if child.name != keep and child.is_dir() and _MANAGED_NAME.fullmatch(child.name):
                    shutil.rmtree(child)
        for pointer in self.path.glob(".current-*.json"):
            if re.fullmatch(r"\.current-[0-9a-f]{32}\.json", pointer.name):
                pointer.unlink()
