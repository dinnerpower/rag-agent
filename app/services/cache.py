from __future__ import annotations

import hashlib
import logging
import pickle
import time
from pathlib import Path
from typing import Any

from app.core.config import Settings

logger = logging.getLogger(__name__)


class MemoryCache:
    def __init__(self, max_size: int = 512, ttl_seconds: int = 3600):
        self._data: dict[str, tuple[float, Any]] = {}
        self.max_size = max_size
        self.ttl = ttl_seconds

    def get(self, key: str) -> Any | None:
        entry = self._data.get(key)
        if entry is None:
            return None
        ts, value = entry
        if time.time() - ts > self.ttl:
            del self._data[key]
            return None
        return value

    def set(self, key: str, value: Any) -> None:
        if len(self._data) >= self.max_size:
            oldest = min(self._data.items(), key=lambda x: x[1][0])
            del self._data[oldest[0]]
        self._data[key] = (time.time(), value)

    def invalidate(self, pattern: str = "") -> int:
        if not pattern:
            count = len(self._data)
            self._data.clear()
            return count
        keys = [k for k in self._data if pattern in k]
        for k in keys:
            del self._data[k]
        return len(keys)


class DiskCache:
    def __init__(self, cache_dir: Path, ttl_seconds: int = 3600):
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.ttl = ttl_seconds

    def _path(self, key: str) -> Path:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]
        return self.cache_dir / digest

    def get(self, key: str) -> Any | None:
        path = self._path(key)
        if not path.exists():
            return None
        try:
            if time.time() - path.stat().st_mtime > self.ttl:
                path.unlink(missing_ok=True)
                return None
            return pickle.loads(path.read_bytes())
        except Exception as exc:
            logger.debug("DiskCache read error: %s", exc)
            return None

    def set(self, key: str, value: Any) -> None:
        try:
            self._path(key).write_bytes(pickle.dumps(value))
        except Exception as exc:
            logger.debug("DiskCache write error: %s", exc)

    def invalidate(self, pattern: str = "") -> int:
        count = 0
        for p in self.cache_dir.iterdir():
            if p.is_file() and p.name.startswith("cache_"):
                if not pattern or pattern in p.name:
                    p.unlink(missing_ok=True)
                    count += 1
        return count


class LayeredCache:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.enabled = settings.cache_enabled
        self.memory = MemoryCache(
            max_size=settings.cache_max_size,
            ttl_seconds=settings.cache_ttl_seconds,
        )
        self.disk = DiskCache(
            cache_dir=settings.cache_dir,
            ttl_seconds=settings.cache_ttl_seconds,
        )

    def _make_key(self, category: str, *parts: str) -> str:
        raw = "::".join([category] + list(parts))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, category: str, *parts: str) -> Any | None:
        if not self.enabled:
            return None
        key = self._make_key(category, *parts)
        value = self.memory.get(key)
        if value is not None:
            return value
        value = self.disk.get(key)
        if value is not None:
            self.memory.set(key, value)
            return value
        return None

    def set(self, category: str, *parts: str, value: Any) -> None:
        if not self.enabled:
            return
        key = self._make_key(category, *parts)
        self.memory.set(key, value)
        self.disk.set(key, value)

    def invalidate(self, category: str = "") -> int:
        mem_count = self.memory.invalidate(category)
        disk_count = self.disk.invalidate(category)
        return mem_count + disk_count
