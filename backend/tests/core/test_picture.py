"""Pictures arrive upright and with all their tones."""

from __future__ import annotations

import io
import struct

import numpy as np
import pytest
from PIL import ExifTags, Image
from PIL.PngImagePlugin import PngInfo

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
    """Pillow turns TIFF files itself, so those cases would show a second turn."""
    exif = Image.Exif()
    exif[ExifTags.Base.Orientation] = orientation
    stored = Image.fromarray(np.ascontiguousarray(_STORED[orientation]))
    picture = read_picture(_file(stored, kind, exif=exif), "L")
    np.testing.assert_array_equal(np.array(picture), _UPRIGHT)


@pytest.mark.parametrize(
    "entry",
    [struct.pack(">HHLf", ExifTags.Base.Software, 11, 1, 1.5), struct.pack(">HHL4s", 0x02BC, 2, 4, b"<x>")],
    ids=["number as the software", "text as the XMP data"],
)
def test_a_photo_is_turned_although_another_exif_entry_is_odd(entry: bytes) -> None:
    """Pillow reads these photos, but it cannot write their EXIF data again."""
    orientation = struct.pack(">HHLHH", ExifTags.Base.Orientation, 3, 1, 6, 0)
    exif = b"Exif\x00\x00MM\x00*" + struct.pack(">LH", 8, 2) + orientation + entry + bytes(4)
    stored = Image.fromarray(np.ascontiguousarray(_STORED[6]))
    picture = read_picture(_file(stored, "PNG", exif=exif), "L")
    np.testing.assert_array_equal(np.array(picture), _UPRIGHT)


def test_a_png_that_was_turned_on_a_mac_is_upright() -> None:
    """A Mac notes the rotation of a PNG only in its XMP data."""
    notes = PngInfo()
    notes.add_itxt("XML:com.adobe.xmp", '<rdf:Description tiff:Orientation="6"/>')
    stored = Image.fromarray(np.ascontiguousarray(_STORED[6]))
    picture = read_picture(_file(stored, "PNG", pnginfo=notes), "L")
    np.testing.assert_array_equal(np.array(picture), _UPRIGHT)


@pytest.mark.parametrize("kind", ["PNG", "TIFF"])
def test_16_bit_gray_keeps_its_tones(kind: str) -> None:
    tones = np.array([[0, 257, 32896, 65535]], dtype=np.uint16)
    picture = read_picture(_file(Image.fromarray(tones), kind))
    np.testing.assert_array_equal(np.array(picture)[0], [[0] * 3, [1] * 3, [128] * 3, [255] * 3])


@pytest.mark.parametrize("damage", [b"damaged", b"[/a]bcde"], ids=["text", "log markup"])
def test_a_photo_with_damaged_exif_data_is_read_as_it_is_stored(damage: bytes) -> None:
    picture = read_picture(_file(Image.fromarray(_UPRIGHT), "PNG", exif=b"Exif\x00\x00" + damage), "L")
    np.testing.assert_array_equal(np.array(picture), _UPRIGHT)
