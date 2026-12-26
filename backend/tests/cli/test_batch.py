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


@pytest.mark.usefixtures("data")
def test_a_batch_goes_on_after_a_photo_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The logger would take the brackets in this error for markup."""
    photos, bundles = tmp_path / "photos", tmp_path / "bundles"
    photos.mkdir()
    for name in ("first", "second"):
        Image.new("RGB", (8, 8)).save(photos / f"{name}.jpg")
    errors = [RuntimeError("no weights in [/srv/models]")]

    def fail_once() -> None:
        if errors:
            raise errors.pop()

    monkeypatch.setattr(batch, "LAMMethod", lambda: StandInMethod(fail_once))
    batch.generate_splattie_batch(photos, bundles)
    assert [bundle.name for bundle in bundles.iterdir()] == ["second.splattie"]
    assert "no weights in [/srv/models]" in capsys.readouterr().out
