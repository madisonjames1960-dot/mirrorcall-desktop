"""Detect what this computer can do, so MirrorCall picks a safe engine and quality."""
from __future__ import annotations

import platform
import subprocess
import sys
from dataclasses import dataclass, field
from typing import List

import psutil


@dataclass
class HardwareInfo:
    os: str
    cpu: str
    cores: int
    threads: int
    ram_gb: float
    gpus: List[str] = field(default_factory=list)
    has_cuda: bool = False
    onnx_providers: List[str] = field(default_factory=list)

    @property
    def gpu_text(self) -> str:
        return ", ".join(self.gpus) if self.gpus else "Not detected"

    @property
    def tier(self) -> str:
        """low = integrated graphics laptop; high = NVIDIA CUDA GPU."""
        if self.has_cuda:
            return "high"
        if self.threads >= 12 and self.ram_gb >= 16:
            return "medium"
        return "low"

    def recommendation(self) -> str:
        if self.tier == "high":
            return "NVIDIA GPU found. Lite engine runs easily; heavier AI engines can be added later."
        return ("No NVIDIA GPU. MirrorCall uses the Lite engine (CPU, real time). "
                "Heavier photo-real engines need a stronger GPU - you can add them later.")


def _windows_gpus() -> List[str]:
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "(Get-CimInstance Win32_VideoController).Name"],
            capture_output=True, text=True, timeout=8,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout
        return [l.strip() for l in out.splitlines() if l.strip()]
    except Exception:
        return []


def _cpu_name() -> str:
    if sys.platform == "win32":
        try:
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                capture_output=True, text=True, timeout=8,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ).stdout.strip()
            if out:
                return out.splitlines()[0].strip()
        except Exception:
            pass
    if sys.platform.startswith("linux"):
        try:
            for line in open("/proc/cpuinfo", encoding="utf-8"):
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def detect() -> HardwareInfo:
    gpus = _windows_gpus() if sys.platform == "win32" else []
    providers: List[str] = []
    try:
        import onnxruntime as ort  # optional
        providers = list(ort.get_available_providers())
    except Exception:
        pass
    has_cuda = "CUDAExecutionProvider" in providers or any("NVIDIA" in g.upper() for g in gpus)
    return HardwareInfo(
        os=f"{platform.system()} {platform.release()}",
        cpu=_cpu_name(),
        cores=psutil.cpu_count(logical=False) or 1,
        threads=psutil.cpu_count(logical=True) or 1,
        ram_gb=round(psutil.virtual_memory().total / 2**30, 1),
        gpus=gpus,
        has_cuda=has_cuda,
        onnx_providers=providers,
    )


def usage() -> dict:
    """Live CPU / RAM use for the dashboard."""
    proc = psutil.Process()
    return {
        "cpu_percent": psutil.cpu_percent(interval=None),
        "ram_percent": psutil.virtual_memory().percent,
        "app_ram_mb": round(proc.memory_info().rss / 2**20),
    }
