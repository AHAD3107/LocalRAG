"""CPU hardware and live metric collection."""
from __future__ import annotations

import platform
from typing import Any

import psutil

from src.monitoring.models import CpuHardware, CpuMetrics


def cpu_hardware() -> CpuHardware:
    frequency = psutil.cpu_freq()
    model = platform.processor().strip()
    if not model:
        model = "Unknown CPU"
    return CpuHardware(
        model=model,
        physical_cores=psutil.cpu_count(logical=False),
        logical_threads=psutil.cpu_count(logical=True),
        base_frequency_mhz=float(frequency.min) if frequency and frequency.min > 0 else None,
        max_frequency_mhz=float(frequency.max) if frequency and frequency.max > 0 else None,
    )


def cpu_metrics() -> CpuMetrics:
    frequency = psutil.cpu_freq()
    utilization = psutil.cpu_percent(interval=None)
    per_core = psutil.cpu_percent(interval=None, percpu=True)
    return CpuMetrics(
        utilization_percent=float(utilization),
        frequency_mhz=float(frequency.current) if frequency and frequency.current > 0 else None,
        per_core_utilization=[float(value) for value in per_core],
    )
