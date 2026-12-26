"""Tests for FastAPI routes (without GPU dependency)."""

import pytest
from httpx import ASGITransport, AsyncClient

from app.config import get_config
from app.main import create_app


@pytest.fixture
def app():
    """Create app without lifespan (no model loading in tests)."""
    return create_app(disable_lifespan=True, settings={**get_config(), "api_key": ""})


@pytest.fixture
def app_with_auth():
    """Create app with API key auth enabled."""
    from app.config import ModelMode, ModelName

    full_config = {
        "mode": ModelMode.SINGLE,
        "default_model": ModelName.ZIMAGE_TURBO,
        "host": "0.0.0.0",
        "port": 2027,
        "hf_endpoint": "https://huggingface.co",
        "gguf_model_path": "",
        "sdcpp_diffusion_model": "",
        "sdcpp_llm_path": "",
        "sdcpp_vae_path": "",
        "api_key": "test-api-key-12345",
    }
    return create_app(disable_lifespan=True, settings=full_config)


# ── API Key Auth Tests ──────────────────────────────────────────────


class TestApiKeyAuth:
    """Tests for API key authentication."""

    @pytest.mark.asyncio
    async def test_no_auth_health_ok(self, app):
        """/health works without API key when auth is disabled (empty key)."""
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/health")
        assert resp.status_code == 200

    @pytest.mark.asyncio
    async def test_auth_enabled_reject_without_key(self, app_with_auth):
        """POST /generate returns 401 when no API key provided."""
        transport = ASGITransport(app=app_with_auth)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post("/generate", json={"prompt": "test"})
        assert resp.status_code == 401
        assert resp.json() == {"error": "Invalid or missing API key"}

    @pytest.mark.asyncio
    async def test_auth_enabled_health_no_key(self, app_with_auth):
        """GET /health works without API key even when auth is enabled."""
        transport = ASGITransport(app=app_with_auth)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/health")
        assert resp.status_code == 200

    @pytest.mark.asyncio
    async def test_auth_enabled_bearer_success(self, app_with_auth):
        """POST /generate with correct Bearer token passes auth."""
        transport = ASGITransport(app=app_with_auth)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/generate",
                json={"prompt": "test"},
                headers={"Authorization": "Bearer test-api-key-12345"},
            )
        # Will not be 401 (may be 503 or other, but auth passes)
        assert resp.status_code != 401

    @pytest.mark.asyncio
    async def test_auth_enabled_x_api_key_success(self, app_with_auth):
        """POST /generate with correct X-API-Key header passes auth."""
        transport = ASGITransport(app=app_with_auth)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/generate",
                json={"prompt": "test"},
                headers={"X-API-Key": "test-api-key-12345"},
            )
        assert resp.status_code != 401

    @pytest.mark.asyncio
    async def test_auth_enabled_wrong_key(self, app_with_auth):
        """POST /generate with wrong API key returns 401."""
        transport = ASGITransport(app=app_with_auth)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/generate",
                json={"prompt": "test"},
                headers={"Authorization": "Bearer wrong-key"},
            )
        assert resp.status_code == 401
        assert resp.json() == {"error": "Invalid or missing API key"}

    @pytest.mark.asyncio
    async def test_auth_disabled_all_requests_pass(self, app):
        """When API key is empty, no auth check is performed."""
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            # /generate without any auth headers should not return 401
            resp = await client.post("/generate", json={"prompt": "test"})
        assert resp.status_code != 401


@pytest.mark.asyncio
async def test_health_endpoint(app):
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "starting"
    assert not data["ready"]


@pytest.mark.asyncio
async def test_generate_missing_prompt(app):
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post("/generate", json={})
    assert resp.status_code == 400
    assert "prompt" in resp.json()["error"]


@pytest.mark.asyncio
async def test_generate_invalid_model(app):
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/generate",
            json={"model": "nonexistent", "prompt": "test"},
        )
    assert resp.status_code == 400
    assert "model" in resp.json()["error"]


@pytest.mark.asyncio
async def test_generate_invalid_dimensions(app):
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/generate",
            json={"prompt": "test", "width": 100},
        )
    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_generate_negative_steps_rejected(app):
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/generate",
            json={"prompt": "test", "steps": -1},
        )
    assert resp.status_code == 400
