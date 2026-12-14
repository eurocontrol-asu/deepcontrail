"""Tests for deepcontrail.contraillife.split — the shipped whole-day split."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from deepcontrail.contraillife.split import load_split

if TYPE_CHECKING:
    from pathlib import Path


def test_load_split_default_is_the_shipped_contraillife_v1_split() -> None:
    split = load_split()

    counts = {
        name: sum(1 for s in split.values() if s.split == name) for name in ("train", "val", "test")
    }
    assert len(split) == 120, "ContrailLife v1.0.0 has 120 sequences"
    assert counts == {"train": 84, "val": 13, "test": 23}, "the split the MTG model was trained on"


def test_load_split_keeps_each_day_in_one_split() -> None:
    split = load_split()

    by_group: dict[str, set[str]] = {}
    for entry in split.values():
        by_group.setdefault(entry.group, set()).add(entry.split)
    assert all(len(splits) == 1 for splits in by_group.values()), "a day never spans two splits"


def test_load_split_reads_a_given_file(tmp_path: Path) -> None:
    path = tmp_path / "s.json"
    path.write_text('{"sequences": {"A": {"split": "test", "group": "d1"}}}', encoding="utf-8")

    split = load_split(path)

    assert split["A"].split == "test"
    assert split["A"].group == "d1"


def test_load_split_rejects_an_unknown_split_name(tmp_path: Path) -> None:
    path = tmp_path / "s.json"
    path.write_text('{"sequences": {"A": {"split": "dev", "group": "d1"}}}', encoding="utf-8")

    with pytest.raises(ValueError, match="dev"):
        load_split(path)
