import csv
import os

import pytest

from src.utils.metrics_history import METRICS_HEADERS, reconcile_metrics


def _write_rows(directory, name, transitions):
    directory.mkdir(exist_ok=True)
    with (directory / name).open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(METRICS_HEADERS[name])
        for transition in transitions:
            writer.writerow([transition] * len(METRICS_HEADERS[name]))


def _rows(directory, name):
    with (directory / name).open(newline="") as file:
        return list(csv.DictReader(file))


def test_same_directory_trims_only_uncommitted_rows_and_can_repeat(tmp_path):
    _write_rows(tmp_path, "episodes.csv", [5, 10, 15])
    _write_rows(tmp_path, "losses.csv", [5, 10, 15])
    committed = {"episodes.csv": 1, "losses.csv": 2}

    reconcile_metrics(tmp_path, tmp_path, committed)
    first = {name: (tmp_path / name).read_bytes() for name in committed}
    reconcile_metrics(tmp_path, tmp_path, committed)

    assert [row["transition_num"] for row in _rows(tmp_path, "episodes.csv")] == ["5"]
    assert [row["transition_num"] for row in _rows(tmp_path, "losses.csv")] == ["5", "10"]
    assert {name: (tmp_path / name).read_bytes() for name in committed} == first


def test_branch_copies_committed_prefix_and_preserves_source_bytes(tmp_path):
    source, destination = tmp_path / "source", tmp_path / "branch"
    _write_rows(source, "episodes.csv", [5, 10])
    _write_rows(source, "losses.csv", [5, 10])
    before = {name: (source / name).read_bytes() for name in METRICS_HEADERS}

    reconcile_metrics(source, destination, {"episodes.csv": 1, "losses.csv": 0})

    assert {name: (source / name).read_bytes() for name in METRICS_HEADERS} == before
    assert len(_rows(destination, "episodes.csv")) == 1
    assert _rows(destination, "losses.csv") == []


@pytest.mark.parametrize("missing", [True, False])
def test_missing_or_shorter_csv_fails_before_changing_either_file(tmp_path, missing):
    _write_rows(tmp_path, "episodes.csv", [5, 10])
    if not missing:
        _write_rows(tmp_path, "losses.csv", [5])
    before = (tmp_path / "episodes.csv").read_bytes()

    with pytest.raises(ValueError, match="losses.csv.*checkpoint commits 2"):
        reconcile_metrics(tmp_path, tmp_path, {"episodes.csv": 1, "losses.csv": 2})

    assert (tmp_path / "episodes.csv").read_bytes() == before


def test_absent_csv_with_zero_committed_rows_creates_header(tmp_path):
    reconcile_metrics(tmp_path, tmp_path, {"episodes.csv": 0, "losses.csv": 0})

    assert all(_rows(tmp_path, name) == [] for name in METRICS_HEADERS)


def test_interrupted_second_replacement_is_safe_to_retry(tmp_path, monkeypatch):
    _write_rows(tmp_path, "episodes.csv", [5, 10])
    _write_rows(tmp_path, "losses.csv", [5, 10])
    real_replace = os.replace
    attempts = 0

    def fail_second_replace(src, dst):
        nonlocal attempts
        attempts += 1
        if attempts == 2:
            raise RuntimeError("interrupted replacement")
        real_replace(src, dst)

    monkeypatch.setattr("src.utils.metrics_history.os.replace", fail_second_replace)
    with pytest.raises(RuntimeError, match="interrupted replacement"):
        reconcile_metrics(tmp_path, tmp_path, {"episodes.csv": 1, "losses.csv": 1})

    assert len(_rows(tmp_path, "episodes.csv")) == 1
    assert len(_rows(tmp_path, "losses.csv")) == 2
    monkeypatch.setattr("src.utils.metrics_history.os.replace", real_replace)
    reconcile_metrics(tmp_path, tmp_path, {"episodes.csv": 1, "losses.csv": 1})
    assert len(_rows(tmp_path, "losses.csv")) == 1


def test_branch_rejects_existing_destination_without_touching_source(tmp_path):
    source, destination = tmp_path / "source", tmp_path / "branch"
    _write_rows(source, "episodes.csv", [5])
    _write_rows(source, "losses.csv", [5])
    _write_rows(destination, "losses.csv", [9])
    before = (destination / "losses.csv").read_bytes()

    with pytest.raises(FileExistsError, match="Destination metrics CSV"):
        reconcile_metrics(source, destination, {"episodes.csv": 1, "losses.csv": 1})

    assert (destination / "losses.csv").read_bytes() == before
    assert not (destination / "episodes.csv").exists()
