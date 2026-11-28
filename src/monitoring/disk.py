"""Storage hardware and live metric collection."""
from __future__ import annotations

import psutil

from src.monitoring.models import DiskMetrics, DiskPartition


def disk_partitions() -> list[DiskPartition]:
    partitions: list[DiskPartition] = []
    for partition in psutil.disk_partitions(all=False):
        try:
            usage = psutil.disk_usage(partition.mountpoint)
        except (OSError, PermissionError):
            continue
        partitions.append(
            DiskPartition(
                device=partition.device,
                mountpoint=partition.mountpoint,
                filesystem_type=partition.fstype,
                total_bytes=int(usage.total),
                used_bytes=int(usage.used),
                free_bytes=int(usage.free),
                utilization_percent=float(usage.percent),
            )
        )
    return partitions


def disk_metrics() -> list[DiskMetrics]:
    return [
        DiskMetrics(
            mountpoint=partition.mountpoint,
            total_bytes=partition.total_bytes,
            used_bytes=partition.used_bytes,
            free_bytes=partition.free_bytes,
            utilization_percent=partition.utilization_percent,
        )
        for partition in disk_partitions()
    ]
