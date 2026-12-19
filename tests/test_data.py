"""Tests for unpacking, checking and caching the files, on tiny synthetic files."""

import io
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from tau3mu.data import extract_archives, load


def write_agreement_csv(folder: Path) -> pd.DataFrame:
    """Write a tiny check_agreement.csv and return its contents."""
    events = pd.DataFrame(
        {"id": [1, 2], "LifeTime": [0.1, 0.2], "signal": [0, 1], "weight": [0.5, 1.0]}
    )
    folder.mkdir(parents=True, exist_ok=True)
    events.to_csv(folder / "check_agreement.csv", index=False)
    return events


def test_load_reads_the_csv_and_then_uses_the_cache(tmp_path: Path) -> None:
    raw, cache = tmp_path / "raw", tmp_path / "cache"
    events = write_agreement_csv(raw)
    pd.testing.assert_frame_equal(load("check_agreement", raw, cache), events)

    (raw / "check_agreement.csv").unlink()
    pd.testing.assert_frame_equal(load("check_agreement", raw, cache), events)


def test_load_reports_missing_columns(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    pd.DataFrame({"id": [1], "signal": [0]}).to_csv(raw / "check_agreement.csv", index=False)
    with pytest.raises(ValueError, match="weight"):
        load("check_agreement", raw, tmp_path / "cache")


def test_load_says_how_to_get_the_data(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="tau3mu data"):
        load("training", tmp_path, tmp_path)


def test_load_rejects_unknown_names(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown table"):
        load("validation", tmp_path, tmp_path)


def test_extract_archives_unpacks_zips_inside_zips(tmp_path: Path) -> None:
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as archive:
        archive.writestr("training.csv", "id,signal\n1,0\n")
    with zipfile.ZipFile(tmp_path / "flavours-of-physics.zip", "w") as archive:
        archive.writestr("training.csv.zip", inner.getvalue())
        archive.writestr("test.csv", "id\n1\n")

    extract_archives(tmp_path)

    assert (tmp_path / "training.csv").read_text().startswith("id,signal")
    assert (tmp_path / "test.csv").exists()
