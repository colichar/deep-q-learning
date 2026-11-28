import csv
import os
import tempfile
from pathlib import Path


METRICS_HEADERS = {
    "episodes.csv": ["transition_num", "episode_num", "episode_reward", "epsilon", "wall_clock_elapsed_seconds"],
    "losses.csv": ["transition_num", "avg_loss"],
}


def reconcile_metrics(source_dir, destination_dir, committed_rows):
    """Restore both CSVs to the row counts published with a checkpoint."""
    destination = Path(destination_dir).resolve()
    source = Path(source_dir).resolve()
    rows_to_keep = {}
    row_counts = {}

    # Load the metrics from the source
    for name, header in METRICS_HEADERS.items():
        path = source / name
        if path.exists():
            with path.open(newline="") as file:
                reader = csv.reader(file)
                if next(reader, None) != header:
                    raise ValueError(f"Metrics CSV '{path}' has an unexpected header.")
                rows = list(reader)
        else:
            rows = []
        count = committed_rows[name]
        if len(rows) < count:
            raise ValueError(f"Metrics CSV '{path}' has {len(rows)} rows, but checkpoint commits {count}.")
        rows_to_keep[name] = rows[:count]   # Keep only the committed rows count reported by the checkpoint
        row_counts[name] = len(rows)

    if source != destination:
        for name in METRICS_HEADERS:
            if (destination / name).exists():
                raise FileExistsError(f"Destination metrics CSV '{destination / name}' already exists.")
    destination.mkdir(parents=True, exist_ok=True)
    # Write files for new branch or replace CSVs that differ from the checkpoint's committed history.
    for name, rows in rows_to_keep.items():
        path = destination / name
        if source == destination and path.exists() and len(rows) == row_counts[name]:
            continue
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", newline="", dir=destination, prefix=f".{name}.",
                                             delete=False) as file:
                temporary = file.name
                writer = csv.writer(file)
                writer.writerow(METRICS_HEADERS[name])
                writer.writerows(rows)
            os.replace(temporary, path)
        finally:
            if temporary and os.path.exists(temporary):
                os.unlink(temporary)
