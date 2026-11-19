import pytest
from fastapi.testclient import TestClient

from adaptos.config import REPO_ROOT, Settings
from adaptos.serving.app import create_app


@pytest.fixture
def client():
    # Port 9 (discard) is never an MLflow server, so /ready must report degraded.
    settings = Settings(config_dir=REPO_ROOT / "configs", mlflow_tracking_uri="http://127.0.0.1:9")
    with TestClient(create_app(settings)) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_info_lists_adapters(client):
    body = client.get("/info").json()
    assert set(body["adapters"]) == {"sql", "summarize", "math"}
    assert body["backends"] == {"training": "lora", "inference": "peft"}


def test_ready_is_degraded_without_mlflow(client):
    r = client.get("/ready")
    assert r.status_code == 503
    assert r.json()["checks"]["mlflow"] is False


def test_metrics_record_requests(client):
    client.get("/health")
    text = client.get("/metrics").text
    assert 'adaptos_http_requests_total{method="GET",path="/health",status="200"}' in text
    assert "adaptos_http_request_duration_seconds_bucket" in text
