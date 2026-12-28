"""Security helpers: response headers, a rate limiter, and personal-data scrubbing."""

import re
import threading
import time
from dataclasses import dataclass

# What the page may load. Everything comes from our own origin: no third-party scripts, fonts or
# trackers. pdf.js needs a worker, WebAssembly (for some image formats) and blob/data images.
CONTENT_SECURITY_POLICY = "; ".join(
    [
        "default-src 'self'",
        "script-src 'self' 'wasm-unsafe-eval'",
        "style-src 'self'",
        "img-src 'self' data: blob:",
        "font-src 'self' data:",
        "connect-src 'self'",
        "worker-src 'self' blob:",
        "object-src 'none'",
        "base-uri 'none'",
        "form-action 'self'",
        "frame-ancestors 'none'",
    ]
)

# /docs (interactive API explorer) loads its assets from a CDN, so it gets no strict policy.
DOCS_PATHS = ("/docs", "/openapi.json")


def security_headers(*, https: bool, path: str) -> dict[str, str]:
    headers = {
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        "Referrer-Policy": "no-referrer",
        "Permissions-Policy": "camera=(), microphone=(), geolocation=(), payment=()",
        "Cross-Origin-Opener-Policy": "same-origin",
        "Cross-Origin-Resource-Policy": "same-origin",
    }
    if not path.startswith(DOCS_PATHS):
        headers["Content-Security-Policy"] = CONTENT_SECURITY_POLICY
    if https:
        headers["Strict-Transport-Security"] = "max-age=63072000; includeSubDomains"
    return headers


# ---- rate limiting ----


@dataclass
class _Bucket:
    tokens: float
    updated: float


class RateLimiter:
    """A token bucket per key: ``per_minute`` requests a minute, with a burst of the same size.

    In memory and per process, which is right for one server. Behind several servers, put the
    limit on the proxy instead.
    """

    def __init__(self, per_minute: int) -> None:
        self.per_minute = per_minute
        self._buckets: dict[str, _Bucket] = {}
        self._lock = threading.Lock()

    def allow(self, key: str, *, now: float | None = None) -> tuple[bool, float]:
        """Return (allowed, seconds until a request would be allowed)."""
        if self.per_minute <= 0:
            return True, 0.0
        now = time.monotonic() if now is None else now
        rate = self.per_minute / 60.0
        with self._lock:
            bucket = self._buckets.get(key)
            if bucket is None:
                bucket = self._buckets[key] = _Bucket(float(self.per_minute), now)
            bucket.tokens = min(
                float(self.per_minute), bucket.tokens + (now - bucket.updated) * rate
            )
            bucket.updated = now
            if bucket.tokens >= 1.0:
                bucket.tokens -= 1.0
                return True, 0.0
            if len(self._buckets) > 10_000:  # forget idle clients so memory stays bounded
                self._buckets = {k: b for k, b in self._buckets.items() if now - b.updated < 120}
            return False, (1.0 - bucket.tokens) / rate


# Calls that start model work or write data: far costlier than reads, so they get a tighter limit.
_HEAVY = re.compile(r"^/documents(?:/[^/]+/(?:ask|extract|risks|reindex))?$|^/search$")


def is_heavy(method: str, path: str) -> bool:
    return method in {"POST", "DELETE"} and _HEAVY.match(path) is not None


# ---- personal data ----

_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
_IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,4})?\b")
_SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CARD = re.compile(r"\b\d(?:[ -]?\d){12,18}\b")
_PHONE = re.compile(r"(?<![\w$,.])\+?\(?\d[\d ()-]{7,}\d(?![\w,.]\d)")


def _luhn(digits: str) -> bool:
    total, alt = 0, False
    for ch in reversed(digits):
        n = int(ch)
        if alt:
            n *= 2
            if n > 9:
                n -= 9
        total += n
        alt = not alt
    return total % 10 == 0


def _card_sub(match: re.Match[str]) -> str:
    digits = re.sub(r"\D", "", match.group(0))
    return "[CARD]" if 13 <= len(digits) <= 19 and _luhn(digits) else match.group(0)


def _phone_sub(match: re.Match[str]) -> str:
    text = match.group(0)
    digits = len(re.sub(r"\D", "", text))
    # A plausible phone number: 9 to 15 digits, written with a "+", brackets or spaced groups.
    # Bare dates, amounts and ids are left alone.
    spaced = len(re.findall(r"[ -]", text)) >= 2
    return "[PHONE]" if 9 <= digits <= 15 and (text.startswith(("+", "(")) or spaced) else text


def scrub_pii(text: str) -> str:
    """Replace emails, card numbers, IBANs, US social security numbers and phone numbers.

    Used on every log line as a safety net: contract text is never logged on purpose, but a
    stray exception message or a model reply should not be able to leak personal data.
    """
    text = _EMAIL.sub("[EMAIL]", text)
    text = _IBAN.sub("[IBAN]", text)
    text = _SSN.sub("[SSN]", text)
    text = _CARD.sub(_card_sub, text)
    return _PHONE.sub(_phone_sub, text)
