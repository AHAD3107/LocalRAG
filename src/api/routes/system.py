"""Local hardware and live metrics API routes."""
from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import TypeVar

from fastapi import APIRouter, HTTPException, Request

from src.monitoring.collector import (
    get_hardware_information,
    get_system_metrics,
    refresh_hardware_information,
)
from src.monitoring.models import HardwareInformation, SystemMetrics

router = APIRouter(prefix="/system", tags=["system"])
T = TypeVar("T")


def _require_loopback(request: Request) -> None:
    host = request.client.host if request.client else ""
    if host not in {"127.0.0.1", "::1", "testclient", "testserver", "localhost"}:
        raise HTTPException(
            status_code=403,
            detail="System monitoring is restricted to local clients.",
        )


async def _call_threaded(function: Callable[[], T]) -> T:
    return await asyncio.to_thread(function)


@router.get("/hardware", response_model=HardwareInformation)
async def system_hardware(request: Request, refresh: bool = False) -> HardwareInformation:
    _require_loopback(request)
    if refresh:
        return await _call_threaded(refresh_hardware_information)
    return await _call_threaded(get_hardware_information)


@router.get("/metrics", response_model=SystemMetrics)
async def system_metrics(request: Request) -> SystemMetrics:
    _require_loopback(request)
    return await _call_threaded(get_system_metrics)
