"""Read a ContrailLife NetCDF frame (``frames/<frame_id>.nc``) as a band array."""

from __future__ import annotations

from typing import TYPE_CHECKING

import netCDF4
import numpy as np

from deepcontrail.contraillife.bands import BAND_KEYS

if TYPE_CHECKING:
    from pathlib import Path


def read_frame(path: str | Path) -> np.ndarray:
    """Return a frame's bands, unchanged, in ``BAND_KEYS`` order.

    Parameters
    ----------
    path
        A frame built by ContrailLife's code (``build_frames.py``) or taken from its
        ``reference_frames.zip``.

    Returns
    -------
    np.ndarray
        ``float32`` ``(H, W, 3)``, row 0 the northern edge; NaN where there is no data.

    Raises
    ------
    ValueError
        If a channel is missing, or the rows do not run from north to south.
    """
    with netCDF4.Dataset(path) as ds:
        ds.set_auto_mask(False)
        missing = [key for key in BAND_KEYS if key not in ds.variables]
        if missing:
            msg = f"{path}: no variable {', '.join(missing)}; expected a ContrailLife frame"
            raise ValueError(msg)
        y = np.asarray(ds.variables["y"][:]) if "y" in ds.variables else None
        if y is None or (y.size > 1 and not bool(np.all(np.diff(y) < 0))):
            msg = (
                f"{path}: rows must run from north to south (y decreasing), as ContrailLife writes"
            )
            raise ValueError(msg)
        bands = np.stack([np.asarray(ds.variables[key][:]) for key in BAND_KEYS], axis=-1)
    return bands.astype(np.float32, copy=False)
