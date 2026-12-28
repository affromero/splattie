"""The entries under [[tool.uv.dependency-metadata]] describe the packages that uv.lock installs."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import NamedTuple

_BACKEND = Path(__file__).resolve().parents[2]

# The sources from which the entries were copied: git addresses with their commit, wheels with their hash.
_COPIED_FROM = {
    "https://github.com/affromero/accelerate.git?rev=5084e3bb086b06e80896a0af1f24dbc227abc961#5084e3bb086b06e80896a0af1f24dbc227abc961",
    "https://github.com/affromero/diffusers.git?rev=fd7d786285e0b6dadbec12ca7d524d3cfc84cdb6#fd7d786285e0b6dadbec12ca7d524d3cfc84cdb6",
    "https://github.com/affromero/flash-attention.git?rev=db2807cc1be6040b001c344b0d542d23e45a515e#db2807cc1be6040b001c344b0d542d23e45a515e",
    "https://github.com/affromero/flash-attention/releases/download/security-2.5.9.post1-1/flash_attn-2.5.9.post1%2Bsecurity.1-cp311-cp311-linux_x86_64.whl#sha256:97625b217797cd912eca287040141af4db00b6698637cac295f2d99b6be58dc7",
    "https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.3.0_cu121/kaolin-0.18.0-cp311-cp311-linux_x86_64.whl#sha256:a90c586bd4420ac322730740e01947078c79a40e58ea348a8ca605dae35cb59a",
    "https://github.com/ShenhanQian/nvdiffrast?branch=backface-culling#22718580f24a313c429ba2c304794c264351f108",
    "https://github.com/facebookresearch/pytorch3d.git#e73a7e7bfc580d1f9225ad9ff7d2c753c320aabd",
    "https://github.com/danielgatis/rembg.git?rev=f56c058f39d7d17813e3b9059e77858fb3e14447#f56c058f39d7d17813e3b9059e77858fb3e14447",
    "https://github.com/camenduru/simple-knn#60f461f4a56b7967e5d8045bf92f8c33f36976d0",
    "https://github.com/affromero/pytorch.git?rev=1bb7c43f24b73280de6e3734cd3a51d3c35c6216#1bb7c43f24b73280de6e3734cd3a51d3c35c6216",
    "https://github.com/affromero/pytorch/releases/download/security-2.3.0-cu121-1/torch-2.3.0%2Bcu121.security1-cp311-cp311-manylinux_2_35_x86_64.whl#sha256:b9a6cd7c7c532a6c66c4f6ef38516d1516fcf40a772098c84ae029b22e63100c",
    "https://data.pyg.org/whl/torch-2.3.0%2Bcu121/torch_scatter-2.1.2%2Bpt23cu121-cp311-cp311-linux_x86_64.whl#sha256:3d2b08965ce0a7832ca0b27130ff20052d1b7ea6bdb5037350bf8fd37df6d189",
    "https://github.com/affromero/transformers.git?rev=3a2715cc85233d2477bc509df395f4b8791dc26f#3a2715cc85233d2477bc509df395f4b8791dc26f",
    "https://github.com/EasternJournalist/utils3d.git?rev=9a4eb15e4021b67b12c460c7057d642626897ec8#9a4eb15e4021b67b12c460c7057d642626897ec8",
}


class _Locked(NamedTuple):
    """A locked package with the place that it comes from."""

    name: str
    version: str
    source: str


def _from_elsewhere() -> list[_Locked]:
    """Return the locked packages that come from git or from an address, and from no index."""
    lock = tomllib.loads((_BACKEND / "uv.lock").read_text())
    return [
        _Locked(
            name=package["name"],
            version=package["version"],
            source="#".join([*package["source"].values(), *(wheel["hash"] for wheel in package.get("wheels", []))]),
        )
        for package in lock["package"]
        if {"git", "url"} & package["source"].keys()
    ]


def test_every_package_from_git_or_an_address_has_one_entry() -> None:
    """Else uv loads the package itself to lock another one, and Dependabot cannot do that. Then no update comes."""
    project = tomllib.loads((_BACKEND / "pyproject.toml").read_text())
    described = {entry["name"]: entry["version"] for entry in project["tool"]["uv"]["dependency-metadata"]}

    assert len(described) == len(project["tool"]["uv"]["dependency-metadata"]), "uv takes only one entry from git"
    assert {(package.name, package.version) for package in _from_elsewhere()} == described.items()


def test_locked_sources_are_those_that_the_entries_were_copied_from() -> None:
    """A fork that moves would keep its old requirements, because uv never compares an entry with its package."""
    locked = {package.source for package in _from_elsewhere()}

    assert locked == _COPIED_FROM, (
        f"The entries describe {sorted(locked - _COPIED_FROM)} in uv.lock, this test expects "
        f"{sorted(_COPIED_FROM - locked)}. Copy the version and the requirements of the new source into its entry in "
        "pyproject.toml, run `uv lock`, and then change the source in this test."
    )
