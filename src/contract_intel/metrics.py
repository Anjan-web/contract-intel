"""Small in-process metrics: request counts and timings, and language-model usage.

Kept in memory on purpose: a demo or a single-server deployment needs no extra service, and
``/metrics`` speaks the Prometheus text format so a real collector can scrape it later. The
numbers reset when the server restarts.
"""

import threading
from collections import defaultdict
from dataclasses import dataclass, field


@dataclass
class _Timing:
    count: int = 0
    total_s: float = 0.0
    max_s: float = 0.0


@dataclass
class LLMUsage:
    calls: int = 0
    errors: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_s: float = 0.0
    max_s: float = 0.0

    @property
    def avg_s(self) -> float:
        return self.total_s / self.calls if self.calls else 0.0


@dataclass
class Registry:
    lock: threading.Lock = field(default_factory=threading.Lock)
    requests: dict[tuple[str, str, int], int] = field(default_factory=lambda: defaultdict(int))
    request_time: dict[tuple[str, str], _Timing] = field(
        default_factory=lambda: defaultdict(_Timing)
    )
    llm: dict[str, LLMUsage] = field(default_factory=lambda: defaultdict(LLMUsage))
    rate_limited: int = 0


REGISTRY = Registry()


def reset() -> None:
    """Forget everything (used by tests)."""
    global REGISTRY
    REGISTRY = Registry()


def record_request(method: str, route: str, status: int, seconds: float) -> None:
    with REGISTRY.lock:
        REGISTRY.requests[(method, route, status)] += 1
        timing = REGISTRY.request_time[(method, route)]
        timing.count += 1
        timing.total_s += seconds
        timing.max_s = max(timing.max_s, seconds)


def record_rate_limited() -> None:
    with REGISTRY.lock:
        REGISTRY.rate_limited += 1


def record_llm_call(
    model: str,
    *,
    seconds: float,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    ok: bool = True,
) -> None:
    with REGISTRY.lock:
        usage = REGISTRY.llm[model]
        usage.calls += 1
        usage.errors += 0 if ok else 1
        usage.prompt_tokens += prompt_tokens
        usage.completion_tokens += completion_tokens
        usage.total_s += seconds
        usage.max_s = max(usage.max_s, seconds)


def estimate_cost(usage: LLMUsage, price_in_per_m: float, price_out_per_m: float) -> float:
    """Cost in the currency the prices are given in. A local model costs nothing."""
    return (
        usage.prompt_tokens * price_in_per_m + usage.completion_tokens * price_out_per_m
    ) / 1_000_000


def llm_summary(price_in_per_m: float, price_out_per_m: float) -> dict[str, object]:
    models: dict[str, dict[str, object]] = {}
    calls = tokens = 0
    cost = 0.0
    with REGISTRY.lock:
        for model, u in REGISTRY.llm.items():
            model_cost = estimate_cost(u, price_in_per_m, price_out_per_m)
            calls += u.calls
            tokens += u.prompt_tokens + u.completion_tokens
            cost += model_cost
            models[model] = {
                "calls": u.calls,
                "errors": u.errors,
                "prompt_tokens": u.prompt_tokens,
                "completion_tokens": u.completion_tokens,
                "avg_seconds": round(u.avg_s, 2),
                "max_seconds": round(u.max_s, 2),
                "estimated_cost": round(model_cost, 6),
            }
    return {
        "models": models,
        "total_calls": calls,
        "total_tokens": tokens,
        "estimated_cost": round(cost, 6),
    }


def _label(value: object) -> str:
    return str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")


def render_prometheus() -> str:
    lines: list[str] = []
    with REGISTRY.lock:
        lines += [
            "# HELP ci_http_requests_total HTTP requests",
            "# TYPE ci_http_requests_total counter",
        ]
        for (method, route, status), n in sorted(REGISTRY.requests.items()):
            lines.append(
                f'ci_http_requests_total{{method="{_label(method)}",route="{_label(route)}",'
                f'status="{status}"}} {n}'
            )
        lines += [
            "# HELP ci_http_request_seconds_sum Time spent serving requests",
            "# TYPE ci_http_request_seconds_sum counter",
        ]
        for (method, route), t in sorted(REGISTRY.request_time.items()):
            labels = f'method="{_label(method)}",route="{_label(route)}"'
            lines.append(f"ci_http_request_seconds_sum{{{labels}}} {t.total_s:.4f}")
            lines.append(f"ci_http_request_seconds_count{{{labels}}} {t.count}")
        lines += [
            "# HELP ci_rate_limited_total Requests refused by the rate limit",
            "# TYPE ci_rate_limited_total counter",
            f"ci_rate_limited_total {REGISTRY.rate_limited}",
            "# HELP ci_llm_calls_total Language-model calls",
            "# TYPE ci_llm_calls_total counter",
        ]
        for model, u in sorted(REGISTRY.llm.items()):
            m = _label(model)
            lines.append(f'ci_llm_calls_total{{model="{m}"}} {u.calls}')
            lines.append(f'ci_llm_errors_total{{model="{m}"}} {u.errors}')
            lines.append(f'ci_llm_tokens_total{{model="{m}",kind="prompt"}} {u.prompt_tokens}')
            lines.append(
                f'ci_llm_tokens_total{{model="{m}",kind="completion"}} {u.completion_tokens}'
            )
            lines.append(f'ci_llm_seconds_sum{{model="{m}"}} {u.total_s:.4f}')
    return "\n".join(lines) + "\n"
