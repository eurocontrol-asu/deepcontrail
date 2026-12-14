"""ContrailLife band keys, the ``bands.json`` manifest, and the standard ash false-colour recipe.

ContrailLife frames hold three channels on a ~1 km UTM grid (see its ``channels.json``):
``ir_105`` (10.5 um, 1 km), ``ir_87`` (8.7 um, 2 km) and ``ir_123_minus_ir_105`` (12.3 um minus
10.5 um, both 2 km), in kelvin, with NaN where there is no data.
"""

from __future__ import annotations

from typing import Any

BAND_KEYS = ("ir_105", "ir_87", "ir_123_minus_ir_105")
"""Channel order of every ``spectral_bands/{split}/<id>.npy`` file the converter writes."""


def band_manifest() -> dict[str, Any]:
    """Return the content of ``spectral_bands/bands.json`` for a ContrailLife dataset.

    Returns
    -------
    dict
        A ``BandManifest`` payload (``format_version`` 1, sensor ``"MTG-I1 FCI"``, ``dtype``
        ``"float32"``, ``nodata`` ``"nan"`` and three channels in :data:`BAND_KEYS` order).
    """
    return {
        "format_version": 1,
        "sensor": "MTG-I1 FCI",
        "dtype": "float32",
        "nodata": "nan",
        "channels": [
            {
                "index": 0,
                "key": "ir_105",
                "units": "K",
                "wavelength_um": 10.5,
                "name": "10.5 um brightness temperature (1 km, HRFI)",
            },
            {
                "index": 1,
                "key": "ir_87",
                "units": "K",
                "wavelength_um": 8.7,
                "name": "8.7 um brightness temperature (2 km, resampled to the grid)",
            },
            {
                "index": 2,
                "key": "ir_123_minus_ir_105",
                "units": "K",
                "wavelength_um": None,
                "name": (
                    "12.3 um minus 10.5 um brightness temperature difference "
                    "(both at 2 km, resampled to the grid)"
                ),
            },
        ],
    }


FALSE_COLOR = {
    "channels": [
        {"bands": ["ir_123_minus_ir_105"], "bounds": [-4.0, 2.0]},
        {"bands": ["ir_105", "ir_87"], "bounds": [-4.0, 5.0]},
        {"bands": ["ir_105"], "bounds": [243.0, 303.0]},
    ]
}
"""The standard ash composite (same bounds as the GOES-16 model) on these bands."""
