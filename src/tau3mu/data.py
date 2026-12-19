"""Download the competition files, check their columns and cache them as parquet."""

import subprocess
import zipfile
from pathlib import Path

import pandas as pd

COMPETITION = "flavours-of-physics"
RAW_DIR = Path("data/raw")
CACHE_DIR = Path("data/cache")

# Columns the project relies on. Loading fails early if one of them is missing.
REQUIRED_COLUMNS = {
    "training": ["id", "signal", "mass", "production", "min_ANNmuon", "SPDhits"],
    "test": ["id"],
    "check_agreement": ["id", "signal", "weight"],
    "check_correlation": ["id", "mass"],
}

DOWNLOAD_HELP = f"""The download failed. Two things are needed:
  1. Accept the rules at https://www.kaggle.com/c/{COMPETITION}/rules
  2. Log in by running: uv run kaggle auth login
Then run 'uv run tau3mu data' again."""


def download(raw_dir: Path = RAW_DIR) -> None:
    """Download all competition files with the Kaggle command line tool and unpack them."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    command = ["kaggle", "competitions", "download", COMPETITION, "-p", str(raw_dir)]
    result = subprocess.run(command, check=False)
    if result.returncode != 0:
        raise RuntimeError(DOWNLOAD_HELP)
    extract_archives(raw_dir)


def extract_archives(folder: Path) -> None:
    """Unpack every zip file in the folder, including zip files that were inside a zip file."""
    done: set[Path] = set()
    while True:
        waiting = [path for path in sorted(folder.glob("*.zip")) if path not in done]
        if not waiting:
            return
        for path in waiting:
            with zipfile.ZipFile(path) as archive:
                archive.extractall(folder)
            done.add(path)


def load(name: str, raw_dir: Path = RAW_DIR, cache_dir: Path = CACHE_DIR) -> pd.DataFrame:
    """Return one competition table.

    The first call reads the CSV file and saves a parquet copy. Later calls read the copy,
    which is much faster.

    Args:
        name: One of the keys of ``REQUIRED_COLUMNS``, for example ``"training"``.
        raw_dir: Folder with the CSV files.
        cache_dir: Folder for the parquet copies.
    """
    if name not in REQUIRED_COLUMNS:
        raise ValueError(f"Unknown table '{name}'. Choose from {list(REQUIRED_COLUMNS)}.")

    cache_path = cache_dir / f"{name}.parquet"
    if cache_path.exists():
        return pd.read_parquet(cache_path)

    csv_path = raw_dir / f"{name}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"{csv_path} not found. Run 'uv run tau3mu data' first.")

    events = pd.read_csv(csv_path)
    missing = [column for column in REQUIRED_COLUMNS[name] if column not in events.columns]
    if missing:
        raise ValueError(f"{csv_path} has no column {missing}.")

    cache_dir.mkdir(parents=True, exist_ok=True)
    events.to_parquet(cache_path, index=False)
    return events


def describe(name: str, events: pd.DataFrame) -> str:
    """Return a short text summary: row count, column count and label counts."""
    lines = [f"{name}: {len(events)} rows, {len(events.columns)} columns"]
    if "signal" in events.columns:
        for label, count in events["signal"].value_counts().sort_index().items():
            lines.append(f"  signal = {label}: {count} rows")
    lines.append(f"  columns: {', '.join(events.columns)}")
    return "\n".join(lines)
