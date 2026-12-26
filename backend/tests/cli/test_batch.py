"""Bundles for a folder of photos."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import ExifTags, Image

from splattie.cli import batch
from tests.stand_in import StandInMethod


@pytest.mark.usefixtures("data")
def test_a_batch_turns_photos_upright(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    photos, bundles = tmp_path / "photos", tmp_path / "bundles"
    photos.mkdir()
    sideways = Image.Exif()
    sideways[ExifTags.Base.Orientation] = 6
    Image.new("RGB", (8, 4)).save(photos / "portrait.jpg", exif=sideways)
    method = StandInMethod()
    monkeypatch.setattr(batch, "LAMMethod", lambda: method)

    batch.generate_splattie_batch(photos, bundles)

    ((photo, mask),) = method.seen
    assert photo.shape == (8, 4, 3)
    assert mask.shape == (8, 4)
    assert (bundles / "portrait.splattie").read_text() == "new bundle"
