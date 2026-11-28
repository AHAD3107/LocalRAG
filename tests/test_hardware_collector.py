"""Tests for the Phase A hardware collectors."""
from __future__ import annotations

from unittest.mock import MagicMock

from src.monitoring.collector import get_hardware_information, get_system_metrics
from src.monitoring.gpu import gpu_provider
from src.monitoring.collector import clear_metrics_cache


def test_hardware_information_schema():
    hardware = get_hardware_information()
    assert hardware.cpu.model
    assert hardware.cpu.physical_cores is None or hardware.cpu.physical_cores > 0
    assert hardware.cpu.logical_threads is None or hardware.cpu.logical_threads > 0
    assert hardware.memory.total_bytes > 0
    assert hardware.disks
    assert hardware.operating_system.name
    assert hardware.operating_system.python_version


def test_live_metrics_schema():
    metrics = get_system_metrics()
    assert metrics.timestamp.tzinfo is not None
    assert 0 <= metrics.cpu.utilization_percent <= 100
    assert len(metrics.cpu.per_core_utilization) > 0
    assert metrics.memory.total_bytes > 0
    assert metrics.memory.used_bytes <= metrics.memory.total_bytes
    assert metrics.process.pid > 0
    assert metrics.process.memory_bytes >= 0
    assert metrics.disks


def test_missing_nvml_package(monkeypatch):
    monkeypatch.setattr("src.monitoring.gpu._NVML_INITIALIZED", False)
    monkeypatch.setattr("src.monitoring.gpu._NVML_IMPORT_ERROR", None)
    monkeypatch.setattr("src.monitoring.gpu._pynvml", None)
    monkeypatch.setattr(
        "src.monitoring.gpu.importlib.util.find_spec",
        lambda name: None,
    )
    provider = gpu_provider()
    assert provider.available is False
    assert provider.name == "nvidia"
    assert "not installed" in provider.message
    assert provider.devices == []


def test_nvml_initialization_failure(monkeypatch):
    fake = MagicMock()
    fake.nvmlInit.side_effect = RuntimeError("driver unavailable")

    monkeypatch.setattr("src.monitoring.gpu._NVML_INITIALIZED", True)
    monkeypatch.setattr("src.monitoring.gpu._pynvml", fake)

    provider = gpu_provider()
    assert provider.available is False
    assert "could not initialize" in provider.message


def test_multiple_gpu_hardware(monkeypatch):
    fake = MagicMock()
    fake.nvmlSystemGetDriverVersion.return_value = "555.42"
    fake.nvmlDeviceGetCount.return_value = 2
    fake.nvmlDeviceGetName.side_effect = ["NVIDIA GPU A", "NVIDIA GPU B"]

    memory_a = MagicMock(total=6 * 1024 ** 3)
    memory_b = MagicMock(total=12 * 1024 ** 3)
    fake.nvmlDeviceGetMemoryInfo.side_effect = [memory_a, memory_b]
    fake.nvmlDeviceGetHandleByIndex.side_effect = [object(), object()]

    monkeypatch.setattr("src.monitoring.gpu._NVML_INITIALIZED", True)
    monkeypatch.setattr("src.monitoring.gpu._pynvml", fake)

    provider = gpu_provider()
    assert provider.available is True
    assert len(provider.devices) == 2
    assert provider.devices[0].model == "NVIDIA GPU A"
    assert provider.devices[1].model == "NVIDIA GPU B"
    assert provider.driver_version == "555.42"


def test_metrics_cache_returns_snapshot_for_two_seconds():
    clear_metrics_cache()
    first = get_system_metrics()
    second = get_system_metrics()
    assert first.timestamp == second.timestamp
