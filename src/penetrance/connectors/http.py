"""Shared HTTP layer for the live-database connectors.

Dependency-free (standard-library ``urllib``) so the package keeps its light
install. Provides:

* exponential-backoff retry on transient network/5xx errors,
* polite rate-limiting between calls to shared, public APIs, and
* an on-disk JSON/text cache keyed by the request, so a batched feature pull is
  reproducible and cheap to re-run offline.

The connectors are meant to be driven by a *one-time batch pull* that
materialises a versioned feature table (see :mod:`penetrance.connectors.features`),
not called per-row inside model training.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

_DEFAULT_CACHE = Path(__file__).resolve().parent / ".cache"
_USER_AGENT = "penetrance-tool/0.1 (research; contact: maintainers)"


class CachedHTTP:
    """Small caching HTTP client with retry + rate-limiting."""

    def __init__(
        self,
        cache_dir: Optional[Path] = None,
        min_interval_s: float = 0.34,
        max_retries: int = 4,
        timeout_s: float = 30.0,
        use_cache: bool = True,
    ):
        self.cache_dir = Path(cache_dir) if cache_dir else _DEFAULT_CACHE
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.min_interval_s = min_interval_s
        self.max_retries = max_retries
        self.timeout_s = timeout_s
        self.use_cache = use_cache
        self._last_call = 0.0

    # ------------------------------------------------------------------ cache
    def _cache_path(self, key: str) -> Path:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]
        return self.cache_dir / f"{digest}.json"

    def _read_cache(self, key: str) -> Optional[Any]:
        if not self.use_cache:
            return None
        path = self._cache_path(key)
        if path.exists():
            try:
                return json.loads(path.read_text())
            except (json.JSONDecodeError, OSError):
                return None
        return None

    def _write_cache(self, key: str, value: Any) -> None:
        if not self.use_cache:
            return
        try:
            self._cache_path(key).write_text(json.dumps(value))
        except OSError:
            pass

    # ------------------------------------------------------------- transport
    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_call
        if elapsed < self.min_interval_s:
            time.sleep(self.min_interval_s - elapsed)
        self._last_call = time.monotonic()

    def _request(self, url: str, data: Optional[bytes], headers: Dict[str, str]) -> str:
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            self._throttle()
            req = urllib.request.Request(url, data=data, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    return resp.read().decode("utf-8")
            except urllib.error.HTTPError as exc:  # pragma: no cover - network
                last_err = exc
                if exc.code < 500 and exc.code != 429:
                    raise
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:  # pragma: no cover
                last_err = exc
            time.sleep(min(2.0 * (2 ** attempt), 32.0))
        raise RuntimeError(f"request to {url} failed after {self.max_retries} retries: {last_err}")

    # ---------------------------------------------------------------- public
    def get_json(self, url: str) -> Any:
        cached = self._read_cache("GET " + url)
        if cached is not None:
            return cached
        text = self._request(url, data=None, headers={"User-Agent": _USER_AGENT, "Accept": "application/json"})
        value = json.loads(text)
        self._write_cache("GET " + url, value)
        return value

    def get_text(self, url: str) -> str:
        cached = self._read_cache("GETTEXT " + url)
        if cached is not None:
            return cached
        text = self._request(url, data=None, headers={"User-Agent": _USER_AGENT})
        self._write_cache("GETTEXT " + url, text)
        return text

    def post_json(self, url: str, payload: Dict[str, Any]) -> Any:
        body = json.dumps(payload)
        cached = self._read_cache(f"POST {url} {body}")
        if cached is not None:
            return cached
        text = self._request(
            url,
            data=body.encode("utf-8"),
            headers={"User-Agent": _USER_AGENT, "Content-Type": "application/json", "Accept": "application/json"},
        )
        value = json.loads(text)
        self._write_cache(f"POST {url} {body}", value)
        return value
