"""Pictures arrive the way a browser shows them."""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import ExifTags, Image

from splattie.picture import read_picture

# The same picture as a camera stores it for each value of the EXIF orientation.
_UPRIGHT = np.array([[10, 60, 110], [160, 210, 250]], dtype=np.uint8)
_STORED = {
    1: _UPRIGHT,
    2: np.fliplr(_UPRIGHT),
    3: np.rot90(_UPRIGHT, 2),
    4: np.flipud(_UPRIGHT),
    5: _UPRIGHT.T,
    6: np.rot90(_UPRIGHT),
    7: np.rot90(_UPRIGHT, 2).T,
    8: np.rot90(_UPRIGHT, -1),
}


def _file(picture: Image.Image, kind: str, **options: object) -> io.BytesIO:
    file = io.BytesIO()
    picture.save(file, format=kind, **options)
    file.seek(0)
    return file


@pytest.mark.parametrize("kind", ["PNG", "TIFF"])
@pytest.mark.parametrize("orientation", sorted(_STORED))
def test_a_photo_is_turned_the_way_the_camera_was_held(orientation: int, kind: str) -> None:
    exif = Image.Exif()
    exif[ExifTags.Base.Orientation] = orientation
    stored = Image.fromarray(np.ascontiguousarray(_STORED[orientation]))
    picture = read_picture(_file(stored, kind, exif=exif), "L")
    np.testing.assert_array_equal(np.array(picture), _UPRIGHT)


@pytest.mark.parametrize("kind", ["PNG", "TIFF"])
def test_16_bit_gray_keeps_its_tones(kind: str) -> None:
    tones = np.array([[0, 257, 32896, 65535]], dtype=np.uint16)
    picture = read_picture(_file(Image.fromarray(tones), kind))
    np.testing.assert_array_equal(np.array(picture)[0], [[0] * 3, [1] * 3, [128] * 3, [255] * 3])


def test_a_photo_with_damaged_exif_data_is_read_as_it_is_stored() -> None:
    picture = read_picture(_file(Image.fromarray(_UPRIGHT), "PNG", exif=b"Exif\x00\x00damaged"), "L")
    np.testing.assert_array_equal(np.array(picture), _UPRIGHT)
