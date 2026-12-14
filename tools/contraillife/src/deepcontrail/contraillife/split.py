"""The whole-day train / validation / test split of ContrailLife sequences.

The shipped file (``split_v1.json``) is the split the MTG-I1 FCI model was trained, selected and
tested on: whole days, so frames 10 minutes apart never sit on both sides. Each sequence has a
``split`` (``train``, ``val`` or ``test``) and a ``group`` (its day, merged with any sequence that
overlaps it in space and time).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class SplitEntry:
    """Where one sequence goes: its split and its day group."""

    split: str
    group: str


def load_split(path: str | Path | None = None) -> dict[str, SplitEntry]:
    """Read a split file: ``{"sequences": {name: {"split": ..., "group": ...}}}``.

    Parameters
    ----------
    path
        A split file; ``None`` reads the shipped ContrailLife v1.0.0 split.

    Returns
    -------
    dict
        Sequence name -> :class:`SplitEntry`.

    Raises
    ------
    ValueError
        If the file has no ``sequences`` mapping, or a split is not train, val or test.
    """
    if path is None:
        text = (
            resources.files("deepcontrail.contraillife")
            .joinpath("split_v1.json")
            .read_text(encoding="utf-8")
        )
        source = "the shipped split_v1.json"
    else:
        text = Path(path).read_text(encoding="utf-8")
        source = str(path)
    payload = json.loads(text)
    sequences = payload.get("sequences") if isinstance(payload, dict) else None
    if not isinstance(sequences, dict):
        msg = f"{source}: expected a 'sequences' mapping"
        raise ValueError(msg)
    split: dict[str, SplitEntry] = {}
    for name, entry in sequences.items():
        if entry.get("split") not in SPLITS:
            msg = f"{source}: sequence {name} has split {entry.get('split')!r}, not one of {SPLITS}"
            raise ValueError(msg)
        split[name] = SplitEntry(split=entry["split"], group=str(entry["group"]))
    return split
