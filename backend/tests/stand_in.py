"""A generation method that needs no GPU."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt
from beartype import beartype
from jaxtyping import Bool, UInt8, jaxtyped

from splattie.storage.local import generation_folder
from splattie.types import GenerationResult


class StandInMethod:
    """Stands in for a GPU method. ``work`` runs where the model would, and ``seen`` keeps each photo with its mask."""

    def __init__(self, work: Callable[[], None] = lambda: None, loading: Callable[[], None] = lambda: None) -> None:
        self._work = work
        self._loading = loading
        self.seen: list[tuple[UInt8[npt.NDArray[np.uint8], "h w 3"], Bool[npt.NDArray[np.bool_], "h w"]]] = []

    def load(self) -> None:
        self._loading()

    def unload(self) -> None:
        """Nothing to unload."""

    @jaxtyped(typechecker=beartype)
    def generate(
        self,
        image: UInt8[npt.NDArray[np.uint8], "h w 3"],
        mask: Bool[npt.NDArray[np.bool_], "h w"],
    ) -> GenerationResult:
        self.seen.append((image, mask))
        with generation_folder() as (model_id, folder):
            self._work()
            (folder / f"{model_id}.splattie").write_text("new bundle")
        url = f"/storage/{model_id}/{model_id}.splattie"
        return GenerationResult(
            model_id=model_id, splattie_url=url, splattie_size_bytes=10, num_gaussians=1, method_id="test"
        )
