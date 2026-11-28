"""RAM hardware and live metric collection."""
from __future__ import annotations

import psutil

from src.monitoring.models import MemoryHardware, MemoryMetrics


def memory_hardware() -> MemoryHardware:
    total = psutil.virtual_memory().total
    return MemoryHardware(total_bytes=int(total), total_gb=round(total / (1024 ** 3), 2))


def memory_metrics() -> MemoryMetrics:
    memory = psutil.virtual_memory()
    return MemoryMetrics(
        total_bytes=int(memory.total),
        used_bytes=int(memory.used),
        available_bytes=int(memory.available),
        utilization_percent=float(memory.percent),
    )
