"""The entries under [[tool.uv.dependency-metadata]] describe the packages that uv.lock installs."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

_BACKEND = Path(__file__).resolve().parents[2]

# The commits and wheels from which the entries were copied. The Linux wheel of torch is
# missing on purpose: it has no entry, uv reads its requirements from the wheel.
_COPIED_FROM: set[tuple[str, str]] = {
    ("accelerate", "5084e3bb086b06e80896a0af1f24dbc227abc961"),
    ("diffusers", "fd7d786285e0b6dadbec12ca7d524d3cfc84cdb6"),
    ("flash-attn", "db2807cc1be6040b001c344b0d542d23e45a515e"),
    ("flash-attn", "flash_attn-2.5.9.post1%2Bsecurity.1-cp311-cp311-linux_x86_64.whl"),
    ("kaolin", "kaolin-0.18.0-cp311-cp311-linux_x86_64.whl"),
    ("nvdiffrast", "22718580f24a313c429ba2c304794c264351f108"),
    ("pytorch3d", "e73a7e7bfc580d1f9225ad9ff7d2c753c320aabd"),
    ("rembg", "f56c058f39d7d17813e3b9059e77858fb3e14447"),
    ("simple-knn", "60f461f4a56b7967e5d8045bf92f8c33f36976d0"),
    ("torch", "1bb7c43f24b73280de6e3734cd3a51d3c35c6216"),
    ("torch-scatter", "torch_scatter-2.1.2%2Bpt23cu121-cp311-cp311-linux_x86_64.whl"),
    ("transformers", "3a2715cc85233d2477bc509df395f4b8791dc26f"),
    ("utils3d", "9a4eb15e4021b67b12c460c7057d642626897ec8"),
}


def test_dependency_metadata_belongs_to_the_locked_sources() -> None:
    """A fork that moves would keep its old requirements, because uv never compares an entry with its package."""
    project = tomllib.loads((_BACKEND / "pyproject.toml").read_text())
    lock = tomllib.loads((_BACKEND / "uv.lock").read_text())
    described = {(entry["name"], entry["version"]) for entry in project["tool"]["uv"]["dependency-metadata"]}
    locked = {
        (package["name"], re.split("[#/]", next(iter(package["source"].values())))[-1])
        for package in lock["package"]
        if (package["name"], package.get("version")) in described
    }

    assert locked == _COPIED_FROM, (
        f"The entries describe {sorted(locked - _COPIED_FROM)} in uv.lock, this test expects "
        f"{sorted(_COPIED_FROM - locked)}. Copy the version and the requirements of the new source into its entry in "
        "pyproject.toml, run `uv lock`, and then change the source in this test."
    )
