"""Local storage: finished bundles that the API serves, and private folders for generations in progress."""

from __future__ import annotations

import fcntl
import os
import shutil
import uuid
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from tempfile import TemporaryDirectory

from klogr import get_logger

logger = get_logger()

# The vendored pipelines change the working directory of the whole process while they run, so no path may depend on it.
START_DIR = Path.cwd()
GENERATION_DIR = START_DIR / "data/generations"
WORK_DIR = START_DIR / "data/work"
_WORK_PREFIX = "splattie-"


@contextmanager
def generation_folder() -> Iterator[tuple[str, Path]]:
    """Yield an asset id and a private folder for one generation.

    The folder holds the photo and everything made from it. It is deleted when the block ends, whether the
    generation worked or not. Only ``<id>.splattie`` moves to the folder that the API serves.
    """
    model_id = uuid.uuid4().hex[:12]
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    GENERATION_DIR.mkdir(parents=True, exist_ok=True)
    remove_abandoned_work()
    served = GENERATION_DIR / model_id
    with _work_lock(fcntl.LOCK_SH), TemporaryDirectory(prefix=_WORK_PREFIX, dir=WORK_DIR) as name:
        folder = Path(name) / model_id
        folder.mkdir()
        yield model_id, folder
        finished = Path(name) / "finished"
        finished.mkdir()
        (folder / f"{model_id}.splattie").rename(finished / f"{model_id}.splattie")
        shutil.move(finished, served)


def remove_abandoned_work() -> None:
    """Delete the work folders of killed processes. A generation that still runs holds the lock and keeps its folder."""
    with suppress(FileNotFoundError, BlockingIOError), _work_lock(fcntl.LOCK_EX | fcntl.LOCK_NB):
        for folder in WORK_DIR.glob(f"{_WORK_PREFIX}*"):
            shutil.rmtree(folder, ignore_errors=True)
            if folder.exists():
                logger.error(f"Could not delete {folder}. It may hold a photo.")


@contextmanager
def _work_lock(mode: int) -> Iterator[None]:
    """Hold the lock of the work area. The system drops it when the process ends, even if it is killed."""
    # On NFS only a file that is open for reading takes a shared lock, hence "a+".
    with (WORK_DIR / ".lock").open("a+") as lock:
        fcntl.flock(lock, mode)
        yield


def get_storage_path(model_id: str, filename: str) -> Path | None:
    """Find a finished bundle. Both names come from URLs, so a match outside the storage folder does not count."""
    if filename != f"{model_id}.splattie":
        return None
    served = os.path.realpath(GENERATION_DIR)
    try:
        path = os.path.realpath(f"{served}/{model_id}/{filename}")
        if path.startswith(f"{served}/") and Path(path).is_file():
            return Path(path)
    except (OSError, ValueError):  # The file system refuses the name, for example because it is too long.
        return None
    return None
