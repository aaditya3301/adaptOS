"""Prometheus metrics exposed by the gateway on /metrics.

Phase 0 only tracks HTTP traffic. Per-adapter quality, drift and retraining metrics
are added in Phase 6.
"""

from __future__ import annotations

from prometheus_client import Counter, Histogram

HTTP_REQUESTS = Counter(
    "adaptos_http_requests_total",
    "HTTP requests handled by the gateway",
    ["method", "path", "status"],
)

HTTP_LATENCY = Histogram(
    "adaptos_http_request_duration_seconds",
    "HTTP request latency in seconds",
    ["method", "path"],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60),
)
