import pytest

from backend.app.main import app

pytestmark = pytest.mark.anyio


async def test_root(client):
    response = await client.get("/")

    assert response.status_code == 200
    assert response.json() == {
        "name": "Visionassistant-minor",
        "description": app.description,
        "version": "0.1.0",
    }


async def test_health(client):
    response = await client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": "0.1.0"}
