import pytest
from httpx import ASGITransport, AsyncClient

from backend.app.main import app


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def client(anyio_backend):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        yield client
