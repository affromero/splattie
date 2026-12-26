"""A generation method that needs no GPU."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from splattie.storage.local import generation_folder
from splattie.types import GenerationResult


class StandInMethod:
    """Stands in for a GPU method. ``work`` runs where the model would, and ``seen`` keeps each photo with its mask."""

    def __init__(self, work: Callable[[], None] = lambda: None) -> None:
        self._work = work
        self.seen: list[tuple[np.ndarray, np.ndarray]] = []

    def load(self) -> None:
        """Nothing to load."""

    def unload(self) -> None:
        """Nothing to unload."""

    def generate(self, image: np.ndarray, mask: np.ndarray) -> GenerationResult:
        self.seen.append((image, mask))
        with generation_folder() as (model_id, folder):
            self._work()
            (folder / f"{model_id}.splattie").write_text("new bundle")
        url = f"/storage/{model_id}/{model_id}.splattie"
        return GenerationResult(
            model_id=model_id, splattie_url=url, splattie_size_bytes=10, num_gaussians=1, method_id="test"
        )
