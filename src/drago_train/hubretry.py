"""Retry policy for every Hub call of the training stack (downloads, listings, uploads, status reads).

Only TEMPORARY errors are retried: HTTP 429 and 5xx, connection resets / drops, timeouts. Anything else (401, 403, 404, a missing repo or file, a hash mismatch, a
bug) fails at once with a clear message (`HubPermanentError`). Waits grow 15, 30, 60, 120, 240, 240, 240 s (8 attempts), are raised to the server's own
Retry-After / RateLimit reset when it is given (at most 900 s), and get 0-20% jitter. A wait that would end after the `deadline` (epoch seconds; the session's
MAX_HOURS budget) is NOT taken: `HubDeadline` is raised instead, so waiting never eats the time reserved for the final checkpoint.
"""
from __future__ import annotations

import random
import re
import time
from typing import Callable

TEMPORARY_NAMES = {"ConnectionError", "ConnectTimeout", "ReadTimeout", "Timeout", "TimeoutError", "ConnectionResetError", "ConnectionAbortedError", "BrokenPipeError",
                   "RemoteDisconnected", "ChunkedEncodingError", "ProtocolError", "ReadError", "ConnectError", "WriteError", "TransportError", "IncompleteRead",
                   "LocalEntryNotFoundError", "SSLError", "ReadTimeoutError", "PoolTimeout", "RemoteProtocolError", "ProxyError"}
PERMANENT_NAMES = {"EntryNotFoundError", "RepositoryNotFoundError", "GatedRepoError", "RevisionNotFoundError", "RemoteEntryNotFoundError", "BadRequestError"}
MAX_SERVER_WAIT_S = 900.0


class HubPermanentError(RuntimeError):
    """A Hub error that will not go away by waiting (401, 403, 404, missing repo / file)."""


class HubRetryExhausted(RuntimeError):
    """Temporary errors on every attempt."""


class HubDeadline(RuntimeError):
    """The next retry wait would end after the session deadline."""


def _chain(e: BaseException):
    seen = set()
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        yield e
        e = e.__cause__ or e.__context__


def status_of(e: BaseException) -> int | None:
    for x in _chain(e):
        r = getattr(x, "response", None)
        sc = getattr(r, "status_code", None)
        if isinstance(sc, int):
            return sc
    return None


def retry_after_of(e: BaseException) -> float | None:
    """Seconds the server asks us to wait: `Retry-After: N` or the HF `RateLimit: ...;t=N` header."""
    for x in _chain(e):
        h = getattr(getattr(x, "response", None), "headers", None)
        if not h:
            continue
        low = {str(k).lower(): str(v) for k, v in dict(h).items()}
        if "retry-after" in low:
            try:
                return max(0.0, float(low["retry-after"]))
            except ValueError:
                pass
        m = re.search(r"\bt=(\d+(?:\.\d+)?)", low.get("ratelimit", ""))
        if m:
            return float(m.group(1))
    return None


def is_not_found(e: BaseException) -> bool:
    return any(type(x).__name__ in ("EntryNotFoundError", "RepositoryNotFoundError", "RemoteEntryNotFoundError") for x in _chain(e)) or status_of(e) == 404


def is_permanent(e: BaseException) -> bool:
    """401 / 403 / 404 and the other 4xx (except 408 / 429), missing repo or file: waiting will not help."""
    sc = status_of(e)
    if sc is not None:
        return 400 <= sc < 500 and sc not in (408, 429)
    names = [c.__name__ for x in _chain(e) for c in type(x).__mro__]
    return "LocalEntryNotFoundError" not in names and any(n in PERMANENT_NAMES for n in names)


def is_temporary(e: BaseException) -> bool:
    sc = status_of(e)
    if sc is not None:
        return sc == 429 or sc >= 500 or sc == 408
    names = [n for x in _chain(e) for n in [c.__name__ for c in type(x).__mro__]]
    if "LocalEntryNotFoundError" in names:               # huggingface_hub raises this when the connection itself failed
        return True
    if any(n in PERMANENT_NAMES for n in names):
        return False
    return any(isinstance(x, (ConnectionError, TimeoutError)) for x in _chain(e)) or any(n in TEMPORARY_NAMES for n in names)


def wait_for(attempt: int, e: BaseException, base_s: float = 15.0, cap_s: float = 240.0, rng: Callable[[], float] = random.random) -> float:
    w = min(cap_s, base_s * 2 ** (attempt - 1))
    ra = retry_after_of(e)
    if ra is not None:
        w = max(w, min(ra, MAX_SERVER_WAIT_S))
    return w * (1.0 + 0.2 * rng())


def call_with_retry(fn: Callable, what: str, attempts: int = 8, base_s: float = 15.0, cap_s: float = 240.0, deadline: float | None = None,
                    sleep: Callable[[float], None] = time.sleep, now: Callable[[], float] = time.time, rng: Callable[[], float] = random.random,
                    log: Callable[[str], None] = print):
    for a in range(1, attempts + 1):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            if not is_temporary(e):
                sc = status_of(e)
                raise HubPermanentError(f"{what}: permanent Hub error{f' (HTTP {sc})' if sc else ''}, not retried: {type(e).__name__}: {str(e)[:300]}") from e
            if a == attempts:
                raise HubRetryExhausted(f"{what}: still failing after {attempts} attempts (temporary error): {type(e).__name__}: {str(e)[:300]}") from e
            w = wait_for(a, e, base_s, cap_s, rng)
            if deadline is not None and now() + w > deadline:
                raise HubDeadline(f"{what}: temporary error ({type(e).__name__}: {str(e)[:200]}); the {w:.0f} s wait would pass the session deadline, giving up now") from e
            log(f"[hub] {what}: temporary error ({type(e).__name__}{', HTTP ' + str(status_of(e)) if status_of(e) else ''}), attempt {a}/{attempts}; waiting {w:.0f} s")
            sleep(w)
