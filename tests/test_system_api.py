"""Tests for LocalRAG system hardware and metrics routes."""
from __future__ import annotations

import asyncio

import httpx
import pytest

from src.api.main import app


def test_system_hardware_endpoint():
    async def exercise():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            response = await client.get("/system/hardware")

        assert response.status_code == 200
        payload = response.json()
        assert payload["cpu"]["model"]
        assert payload["memory"]["total_bytes"] > 0
        assert payload["gpu_provider"]["name"] == "nvidia"
        assert isinstance(payload["gpus"], list)
        assert isinstance(payload["disks"], list)
        assert payload["operating_system"]["python_version"]

    asyncio.run(exercise())


def test_system_metrics_endpoint():
    async def exercise():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            response = await client.get("/system/metrics")

        assert response.status_code == 200
        payload = response.json()
        assert payload["timestamp"]
        assert payload["cpu"]["utilization_percent"] is not None
        assert isinstance(payload["cpu"]["per_core_utilization"], list)
        assert payload["memory"]["total_bytes"] > 0
        assert isinstance(payload["gpus"], list)
        assert payload["process"]["pid"] > 0
        assert payload["process"]["memory_bytes"] >= 0
        assert isinstance(payload["disks"], list)

    asyncio.run(exercise())


def test_system_hardware_rejects_remote_client(monkeypatch):
    from src.api.routes.system import _require_loopback
    from fastapi import HTTPException
    from starlette.requests import Request

    request = Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/system/hardware",
            "headers": [],
            "client": ("192.168.1.20", 50000),
        }
    )

    with pytest.raises(HTTPException) as exc:
        _require_loopback(request)
    assert exc.value.status_code == 403
