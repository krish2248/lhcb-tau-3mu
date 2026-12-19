"""Tests that the published numbers are exactly the ones in reports/metrics.json."""

import pytest

from tau3mu.features import FORBIDDEN
from tau3mu.metrics import CVM_LIMIT, KS_LIMIT
from tau3mu.report import (
    DATA_NOTES_BLOCKS,
    DATA_NOTES_PATH,
    README_BLOCKS,
    README_PATH,
    fill_blocks,
    read_metrics,
    replace_block,
    round_floats,
)


def test_readme_matches_the_metrics_file() -> None:
    text = README_PATH.read_text(encoding="utf-8")
    assert fill_blocks(text, README_BLOCKS, read_metrics()) == text


def test_data_notes_match_the_metrics_file() -> None:
    text = DATA_NOTES_PATH.read_text(encoding="utf-8")
    assert fill_blocks(text, DATA_NOTES_BLOCKS, read_metrics()) == text


def test_final_model_uses_no_forbidden_column() -> None:
    assert not set(read_metrics()["selection"]["final_features"]) & set(FORBIDDEN)


def test_final_model_passes_both_checks() -> None:
    final = read_metrics()["final"]
    assert final["ks"]["value"] < KS_LIMIT
    assert final["cvm"]["value"] < CVM_LIMIT


def test_replace_block_changes_only_the_block() -> None:
    text = "a\n<!-- x:start -->\nold\n<!-- x:end -->\nb"
    assert replace_block(text, "x", "new") == "a\n<!-- x:start -->\nnew\n<!-- x:end -->\nb"


def test_replace_block_needs_the_markers() -> None:
    with pytest.raises(ValueError, match="markers"):
        replace_block("no markers", "x", "new")


def test_round_floats_works_on_nested_values() -> None:
    assert round_floats({"a": [0.12345678, 1]}) == {"a": [0.123457, 1]}
