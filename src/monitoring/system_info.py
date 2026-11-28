"""Operating system and Python runtime detection."""
from __future__ import annotations

import platform
import sys

from src.monitoring.models import OperatingSystem


def operating_system() -> OperatingSystem:
    return OperatingSystem(
        name=f"{platform.system()}",
        release=platform.release(),
        version=platform.version(),
        machine_architecture=platform.machine(),
        python_version=platform.python_version(),
    )
