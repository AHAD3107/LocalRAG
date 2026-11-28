"""NVIDIA GPU detection and live sampling through NVML."""
from __future__ import annotations

import importlib.util
import logging
from threading import Lock
from typing import Any

from src.monitoring.models import GpuHardware, GpuMetrics, GpuProvider

logger = logging.getLogger(__name__)

_NVML_LOCK = Lock()
_NVML_INITIALIZED = False
_NVML_IMPORT_ERROR: str | None = None
_pynvml: Any | None = None


def _load_nvml() -> Any | None:
    global _pynvml, _NVML_INITIALIZED, _NVML_IMPORT_ERROR
    if _NVML_INITIALIZED:
        return _pynvml

    with _NVML_LOCK:
        if _NVML_INITIALIZED:
            return _pynvml
        _NVML_INITIALIZED = True
        if importlib.util.find_spec("pynvml") is None:
            _NVML_IMPORT_ERROR = "nvidia-ml-py is not installed"
            return None
        try:
            import pynvml

            _pynvml = pynvml
            return _pynvml
        except Exception as exc:
            _NVML_IMPORT_ERROR = f"NVML package could not be imported: {exc}"
            return None


def _safe_nvml_value(callback: Any, default: Any = None) -> Any:
    pynvml = _load_nvml()
    if pynvml is None:
        return default
    try:
        return callback(pynvml)
    except Exception:
        return default


def gpu_provider() -> GpuProvider:
    pynvml = _load_nvml()
    if pynvml is None:
        message = _NVML_IMPORT_ERROR or "NVIDIA NVML is unavailable"
        return GpuProvider(name="nvidia", available=False, message=message)

    try:
        pynvml.nvmlInit()
        device_count = pynvml.nvmlDeviceGetCount()
        driver = str(pynvml.nvmlSystemGetDriverVersion())
    except Exception as exc:
        message = f"NVIDIA NVML could not initialize: {exc}"
        return GpuProvider(name="nvidia", available=False, message=message)

    devices: list[GpuHardware] = []
    for index in range(device_count):
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            model = str(pynvml.nvmlDeviceGetName(handle))
            memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
            devices.append(
                GpuHardware(
                    index=index,
                    model=model,
                    vendor="NVIDIA",
                    total_vram_bytes=int(memory.total),
                    total_vram_gb=round(memory.total / (1024 ** 3), 2),
                    driver_version=driver,
                )
            )
        except Exception as exc:
            logger.debug("Could not read NVIDIA GPU %d: %s", index, exc)

    if not devices:
        return GpuProvider(
            name="nvidia",
            available=False,
            message="NVIDIA NVML initialized, but no supported GPU devices were reported",
            driver_version=driver,
        )

    return GpuProvider(
        name="nvidia",
        available=True,
        message=f"{len(devices)} NVIDIA GPU(s) detected",
        devices=devices,
        driver_version=driver,
    )


def gpu_metrics(provider: GpuProvider | None = None) -> list[GpuMetrics]:
    provider = provider or gpu_provider()
    if not provider.available:
        return []

    pynvml = _load_nvml()
    if pynvml is None:
        return []

    try:
        pynvml.nvmlInit()
    except Exception:
        return []

    samples: list[GpuMetrics] = []
    for device in provider.devices:
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(device.index)
            memory = pynvml.nvmlDeviceGetMemoryInfo(handle)

            utilization = _safe_nvml_value(
                lambda module: module.nvmlDeviceGetUtilizationRates(handle).gpu
            )
            memory_utilization = _safe_nvml_value(
                lambda module: module.nvmlDeviceGetUtilizationRates(handle).memory
            )
            temperature = _safe_nvml_value(
                lambda module: module.nvmlDeviceGetTemperature(handle, module.NVML_TEMPERATURE_GPU)
            )
            power = _safe_nvml_value(
                lambda module: module.nvmlDeviceGetPowerUsage(handle) / 1000.0
            )

            samples.append(
                GpuMetrics(
                    index=device.index,
                    model=device.model,
                    utilization_percent=float(utilization) if utilization is not None else None,
                    memory_utilization_percent=(
                        float(memory_utilization) if memory_utilization is not None else None
                    ),
                    used_vram_bytes=int(memory.used),
                    free_vram_bytes=int(memory.free),
                    total_vram_bytes=int(memory.total),
                    temperature_c=float(temperature) if temperature is not None else None,
                    power_watts=float(power) if power is not None else None,
                )
            )
        except Exception as exc:
            logger.debug("Could not sample NVIDIA GPU %d: %s", device.index, exc)
            samples.append(
                GpuMetrics(
                    index=device.index,
                    model=device.model,
                )
            )
    return samples


def nvml_shutdown() -> None:
    pynvml = _load_nvml()
    if pynvml is not None:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass
