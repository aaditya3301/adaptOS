"""AdaptOS gateway (Phase 0 skeleton).

Run with:  uvicorn adaptos.serving.app:create_app --factory --port 8000

Phase 5 adds /chat, /feedback and the admin endpoints on top of this.
"""

from __future__ import annotations

import time
import urllib.error
import urllib.request

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from adaptos import __version__
from adaptos.config import Settings, get_settings, load_config
from adaptos.log import configure_logging, get_logger
from adaptos.monitoring.metrics import HTTP_LATENCY, HTTP_REQUESTS

logger = get_logger(__name__)


def _mlflow_reachable(tracking_uri: str, timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(f"{tracking_uri.rstrip('/')}/health", timeout=timeout) as r:
            return r.status == 200
    except (urllib.error.URLError, TimeoutError, ValueError):
        return False


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)
    config = load_config(settings.config_dir)

    app = FastAPI(title="AdaptOS Gateway", version=__version__)
    app.state.settings = settings
    app.state.config = config

    @app.middleware("http")
    async def record_metrics(request: Request, call_next):
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            route = request.scope.get("route")
            # Use the route template (not the raw URL) to keep label cardinality bounded.
            path = getattr(route, "path", "unmatched")
            if path != "/metrics":
                HTTP_REQUESTS.labels(request.method, path, str(status)).inc()
                HTTP_LATENCY.labels(request.method, path).observe(time.perf_counter() - start)

    @app.get("/health")
    def health() -> dict[str, str]:
        """Liveness: the process is up."""
        return {"status": "ok"}

    @app.get("/ready")
    def ready() -> JSONResponse:
        """Readiness: dependencies the gateway needs are reachable."""
        checks = {"mlflow": _mlflow_reachable(settings.mlflow_tracking_uri)}
        ok = all(checks.values())
        return JSONResponse(
            status_code=200 if ok else 503,
            content={"status": "ready" if ok else "degraded", "checks": checks},
        )

    @app.get("/info")
    def info() -> dict:
        return {
            "version": __version__,
            "base_model": config.base_model.name,
            "backends": config.backends.model_dump(),
            "adapters": {
                name: {"description": a.description, "registered_model": a.registered_model}
                for name, a in config.adapters.items()
            },
        }

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    logger.info("Gateway ready with adapters: %s", ", ".join(config.adapters))
    return app
