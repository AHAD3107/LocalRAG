"""Pydantic models for hardware specifications and live metrics."""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class CpuHardware(BaseModel):
    model: str
    physical_cores: int | None = Field(default=None, ge=0)
    logical_threads: int | None = Field(default=None, ge=0)
    base_frequency_mhz: float | None = Field(default=None, ge=0)
    max_frequency_mhz: float | None = Field(default=None, ge=0)


class MemoryHardware(BaseModel):
    total_bytes: int = Field(ge=0)
    total_gb: float = Field(ge=0)


class GpuHardware(BaseModel):
    index: int = Field(ge=0)
    model: str
    vendor: str = "NVIDIA"
    total_vram_bytes: int | None = Field(default=None, ge=0)
    total_vram_gb: float | None = Field(default=None, ge=0)
    driver_version: str | None = None


class DiskPartition(BaseModel):
    device: str
    mountpoint: str
    filesystem_type: str
    total_bytes: int = Field(ge=0)
    used_bytes: int = Field(ge=0)
    free_bytes: int = Field(ge=0)
    utilization_percent: float = Field(ge=0)


class OperatingSystem(BaseModel):
    name: str
    release: str
    version: str
    machine_architecture: str
    python_version: str


class GpuProvider(BaseModel):
    name: Literal["nvidia"]
    available: bool
    message: str
    devices: list[GpuHardware] = Field(default_factory=list)
    driver_version: str | None = None


class HardwareInformation(BaseModel):
    cpu: CpuHardware
    memory: MemoryHardware
    gpus: list[GpuHardware]
    gpu_provider: GpuProvider
    disks: list[DiskPartition]
    operating_system: OperatingSystem


class CpuMetrics(BaseModel):
    utilization_percent: float | None = Field(default=None, ge=0, le=100)
    frequency_mhz: float | None = Field(default=None, ge=0)
    per_core_utilization: list[float] = Field(default_factory=list)


class MemoryMetrics(BaseModel):
    total_bytes: int = Field(ge=0)
    used_bytes: int = Field(ge=0)
    available_bytes: int = Field(ge=0)
    utilization_percent: float = Field(ge=0)


class GpuMetrics(BaseModel):
    index: int = Field(ge=0)
    model: str
    utilization_percent: float | None = Field(default=None, ge=0, le=100)
    memory_utilization_percent: float | None = Field(default=None, ge=0, le=100)
    used_vram_bytes: int | None = Field(default=None, ge=0)
    free_vram_bytes: int | None = Field(default=None, ge=0)
    total_vram_bytes: int | None = Field(default=None, ge=0)
    temperature_c: float | None = Field(default=None)
    power_watts: float | None = Field(default=None, ge=0)


class DiskMetrics(BaseModel):
    mountpoint: str
    total_bytes: int = Field(ge=0)
    used_bytes: int = Field(ge=0)
    free_bytes: int = Field(ge=0)
    utilization_percent: float = Field(ge=0)


class LocalRagProcessMetrics(BaseModel):
    pid: int = Field(ge=1)
    cpu_percent: float = Field(ge=0)
    memory_bytes: int = Field(ge=0)
    memory_percent: float = Field(ge=0)


class SystemMetrics(BaseModel):
    timestamp: datetime
    cpu: CpuMetrics
    memory: MemoryMetrics
    gpus: list[GpuMetrics]
    disks: list[DiskMetrics]
    process: LocalRagProcessMetrics
