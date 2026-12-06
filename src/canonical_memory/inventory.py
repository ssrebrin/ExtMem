from __future__ import annotations

import ctypes
import importlib.metadata
import json
import os
import platform
import subprocess
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


def request_json(url: str, data: dict | None = None, timeout: int = 5) -> dict:
    request = urllib.request.Request(url, data=json.dumps(data).encode() if data is not None else None,
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def inventory() -> dict:
    result = {"recorded_at_utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(), "python_executable": os.sys.executable,
              "os": platform.platform(), "logical_cpus": os.cpu_count(),
              "cpu": os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()),
              "packages": {}, "services": {}, "hardware_errors": []}
    for package in ("torch", "numpy", "transformers", "sentence-transformers", "qdrant-client", "jsonschema", "matplotlib", "pypdf"):
        try:
            result["packages"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result["packages"][package] = None
    if os.name == "nt":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                result["cpu"] = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()

            class MemoryStatus(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                            *[(name, ctypes.c_ulonglong) for name in ("total_phys", "avail_phys", "total_page", "avail_page", "total_virtual", "avail_virtual", "extended")]]

            memory = MemoryStatus()
            memory.length = ctypes.sizeof(memory)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
                raise OSError("GlobalMemoryStatusEx failed")
            result["ram_bytes"] = memory.total_phys
        except Exception as error:
            result["hardware_errors"].append(f"Windows hardware information: {error}")
    for name, url in (("ollama_version", "http://127.0.0.1:11434/api/version"),
                      ("ollama_models", "http://127.0.0.1:11434/api/tags"),
                      ("qdrant", "http://127.0.0.1:6333/")):
        try:
            result["services"][name] = {"available": True, "response": request_json(url)}
        except Exception as error:
            result["services"][name] = {"available": False, "error": str(error)}
    for model in ("llama3.1:8b", "nomic-embed-text:latest"):
        try:
            show = request_json("http://127.0.0.1:11434/api/show", {"model": model})
            result.setdefault("ollama_show", {})[model] = {
                key: show.get(key) for key in ("details", "parameters", "model_info", "template", "license")}
        except Exception as error:
            result.setdefault("ollama_show", {})[model] = {"error": str(error)}
    cache = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))) / "hub"
    result["e5_cached_snapshots"] = [p.name for p in (cache / "models--intfloat--multilingual-e5-base" / "snapshots").glob("*") if p.is_dir()]
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=5, check=True)
        result["nvidia_gpu"] = gpu.stdout.strip()
    except Exception as error:
        result["hardware_errors"].append(f"GPU information: {error}")
    return result
