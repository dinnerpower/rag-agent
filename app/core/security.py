from __future__ import annotations

import re
import uuid
from pathlib import Path


SAFE_FILENAME_PATTERN = re.compile(r"[^A-Za-z0-9._\-\u4e00-\u9fff]+")
KB_PATTERN = re.compile(r"[^A-Za-z0-9_\-\u4e00-\u9fff]+")


def safe_filename(filename: str) -> str:
    """Return a conservative file name safe for local storage."""

    name = Path(filename or "upload.bin").name.strip()
    name = SAFE_FILENAME_PATTERN.sub("_", name)
    if not name or name in {".", ".."}:
        name = f"upload-{uuid.uuid4().hex}.bin"
    return name[:180]


def normalize_knowledge_base(name: str | None) -> str:
    """Normalize a knowledge-base/collection name for Chroma and metadata DB."""

    value = (name or "default").strip()
    value = KB_PATTERN.sub("_", value)
    value = value.strip("._-") or "default"
    # Chroma collection names are safest with 3+ chars.
    if len(value) < 3:
        value = f"kb_{value}"
    return value[:60]
