from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_returns_infrastructure_status() -> None:
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.json()["service"] == "medixai-api"
    assert response.json()["status"] == "ok"
    assert response.json()["api_version"] == "v1"
