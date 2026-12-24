"""检索结果缓存。值为 JSON 文本，None 表示未命中，"[]" 是有效命中。"""

import time
from heapq import heappop, heappush
from threading import Lock
from typing import Protocol

import redis


class CacheBackend(Protocol):
    backend_name: str

    def get(self, key: str) -> str | None: ...
    def set(self, key: str, value: str, ttl_seconds: int) -> None: ...
    def get_version(self) -> int: ...
    def bump_version(self) -> int: ...
    def close(self) -> None: ...


class InMemoryTTLCache:
    backend_name = "memory"

    def __init__(self):
        self._lock = Lock()
        self._version = 0
        self._values: dict[str, tuple[float, str]] = {}
        self._expires: list[tuple[float, str]] = []

    def get(self, key: str) -> str | None:
        with self._lock:
            item = self._values.get(key)
            if item is None:
                return None
            if item[0] <= time.monotonic():
                del self._values[key]
                return None
            return item[1]

    def set(self, key: str, value: str, ttl_seconds: int) -> None:
        with self._lock:
            now = time.monotonic()
            # 旧版本的键不会再被读取，按到期时间回收，避免扫描整个字典。
            while self._expires and self._expires[0][0] <= now:
                expiry, old_key = heappop(self._expires)
                old = self._values.get(old_key)
                if old is not None and old[0] == expiry:
                    del self._values[old_key]
            deadline = now + ttl_seconds
            self._values[key] = (deadline, value)
            heappush(self._expires, (deadline, key))

    def get_version(self) -> int:
        with self._lock:
            return self._version

    def bump_version(self) -> int:
        with self._lock:
            self._version += 1
            return self._version

    def close(self) -> None:
        with self._lock:
            self._values.clear()
            self._expires.clear()


class RedisCache:
    backend_name = "redis"
    VERSION_KEY = "splatops:rag:kb_version"

    def __init__(self, redis_url: str):
        self.client = redis.Redis.from_url(
            redis_url, decode_responses=True, socket_connect_timeout=0.5, socket_timeout=0.5,
        )

    def get(self, key: str) -> str | None:
        return self.client.get(key)

    def set(self, key: str, value: str, ttl_seconds: int) -> None:
        self.client.set(key, value, ex=ttl_seconds)

    def get_version(self) -> int:
        return int(self.client.get(self.VERSION_KEY) or 0)

    def bump_version(self) -> int:
        return int(self.client.incr(self.VERSION_KEY))

    def close(self) -> None:
        self.client.close()
