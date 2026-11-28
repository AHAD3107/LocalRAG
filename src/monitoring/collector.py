"""Cached hardware information and live system metric collection."""
from __future__ import annotations

from datetime import datetime, timezone
from threading import Lock
from time import monotonic

import psutil

from src.monitoring.cpu import cpu_hardware, cpu_metrics
from src.monitoring.disk import disk_metrics, disk_partitions
from src.monitoring.gpu import gpu_metrics, gpu_provider
from src.monitoring.memory import memory_hardware, memory_metrics
from src.monitoring.models import (
    HardwareInformation,
    LocalRagProcessMetrics,
    SystemMetrics,
)
from src.monitoring.system_info import operating_system

_HARDWARE_LOCK = Lock()
_HARDWARE_CACHE: HardwareInformation | None = None
_METRIC_LOCK = Lock()
_METRIC_CACHE: SystemMetrics | None = None
_METRIC_CACHE_AT: float = 0.0
METRIC_CACHE_SECONDS = 2.0


def get_hardware_information() -> HardwareInformation:
    global _HARDWARE_CACHE
    if _HARDWARE_CACHE is not None:
        return _HARDWARE_CACHE
    with _HARDWARE_LOCK:
        if _HARDWARE_CACHE is not None:
            return _HARDWARE_CACHE
        provider = gpu_provider()
        _HARDWARE_CACHE = HardwareInformation(
            cpu=cpu_hardware(),
            memory=memory_hardware(),
            gpus=provider.devices,
            gpu_provider=provider,
            disks=disk_partitions(),
            operating_system=operating_system(),
        )
    return _HARDWARE_CACHE


def refresh_hardware_information() -> HardwareInformation:
    global _HARDWARE_CACHE
    with _HARDWARE_LOCK:
        provider = gpu_provider()
        _HARDWARE_CACHE = HardwareInformation(
            cpu=cpu_hardware(),
            memory=memory_hardware(),
            gpus=provider.devices,
            gpu_provider=provider,
            disks=disk_partitions(),
            operating_system=operating_system(),
        )
    return _HARDWARE_CACHE


def get_process_metrics() -> LocalRagProcessMetrics:
    process = psutil.Process()
    with process.oneshot():
        cpu_percent = float(process.cpu_percent(interval=None))
        memory = process.memory_info()
        memory_percent = float(process.memory_percent())
    return LocalRagProcessMetrics(
        pid=process.pid,
        cpu_percent=cpu_percent,
        memory_bytes=int(memory.rss),
        memory_percent=memory_percent,
    )


def get_system_metrics() -> SystemMetrics:
    global _METRIC_CACHE, _METRIC_CACHE_AT
    now = monotonic()
    if _METRIC_CACHE is not None and now - _METRIC_CACHE_AT < METRIC_CACHE_SECONDS:
        return _METRIC_CACHE
    with _METRIC_LOCK:
        now = monotonic()
        if _METRIC_CACHE is not None and now - _METRIC_CACHE_AT < METRIC_CACHE_SECONDS:
            return _METRIC_CACHE
        provider = gpu_provider()
        _METRIC_CACHE = SystemMetrics(
            timestamp=datetime.now(timezone.utc),
            cpu=cpu_metrics(),
            memory=memory_metrics(),
            gpus=gpu_metrics(provider),
            disks=disk_metrics(),
            process=get_process_metrics(),
        )
        _METRIC_CACHE_AT = monotonic()
    return _METRIC_CACHE


def clear_metrics_cache() -> None:
    global _METRIC_CACHE, _METRIC_CACHE_AT
    with _METRIC_LOCK:
        _METRIC_CACHE = None
        _METRIC_CACHE_AT = 0.0
