"""Tests for deepcontrail.contraillife.bands — the bands.json manifest."""

from __future__ import annotations

from deepcontrail.contraillife.bands import BAND_KEYS, band_manifest
from deepcontrail.core.contract import BandManifest


def test_band_manifest_is_a_valid_manifest_in_band_key_order() -> None:
    manifest = BandManifest.model_validate(band_manifest())

    assert tuple(c.key for c in manifest.channels) == BAND_KEYS, "channel order = file order"
    assert manifest.nodata == "nan", "NaN marks no-data pixels in ContrailLife frames"
    assert manifest.dtype == "float32"


def test_band_keys_match_the_contraillife_channel_names() -> None:
    assert BAND_KEYS == ("ir_105", "ir_87", "ir_123_minus_ir_105"), (
        "the keys are ContrailLife's channels.json keys; the MTG model's composite refers to them"
    )


def test_false_color_refers_only_to_manifest_keys() -> None:
    from deepcontrail.contraillife.bands import FALSE_COLOR
    from deepcontrail.core.false_color import FalseColorConfig, check_false_color

    config = FalseColorConfig.model_validate(FALSE_COLOR)

    check_false_color(
        config, BandManifest.model_validate(band_manifest())
    )  # raises if a key is unknown
    assert [c.bounds for c in config.channels] == [(-4.0, 2.0), (-4.0, 5.0), (243.0, 303.0)], (
        "the standard ash bounds, the same as the GOES-16 model's"
    )
