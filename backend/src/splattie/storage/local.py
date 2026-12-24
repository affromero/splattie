"""Local file storage for uploads and generated models."""

from __future__ import annotations

import uuid
from pathlib import Path

UPLOAD_DIR = Path("data/uploads")
GENERATION_DIR = Path("data/generations")


def save_upload(data: bytes, suffix: str = ".png") -> tuple[str, Path]:
    """Save an uploaded file and return (id, path)."""
    file_id = uuid.uuid4().hex[:12]
    upload_dir = UPLOAD_DIR / file_id
    upload_dir.mkdir(parents=True, exist_ok=True)
    file_path = upload_dir / f"original{suffix}"
    file_path.write_bytes(data)
    return file_id, file_path


def get_storage_path(model_id: str, filename: str) -> Path | None:
    """Find a stored file. Both names come from URLs, so a match outside the storage folders does not count."""
    for base in (GENERATION_DIR, UPLOAD_DIR):
        path = base / model_id / filename
        try:
            if path.is_file() and path.resolve().is_relative_to(base.resolve()):
                return path
        except OSError:  # The file system refuses the name, for example because it is too long.
            continue
    return None
