"""Measure available process RSS and dedicated on-disk index size."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path


def rss_bytes(pid: int) -> int:
    if os.name == "nt":
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD), ("faults", wintypes.DWORD),
                *[(name, ctypes.c_size_t) for name in (
                    "peak_rss", "rss", "peak_paged", "paged", "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile",
                )],
            ]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x0400 | 0x0010, False, pid)
        if not handle:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
            counters = Counters()
            counters.cb = ctypes.sizeof(counters)
            if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                raise ctypes.WinError(ctypes.get_last_error())
            return counters.rss
        finally:
            kernel.CloseHandle(handle)
    if os.path.exists("/proc/self/statm"):
        pages = Path(f"/proc/{pid}/statm").read_text().split()
        return int(pages[1]) * os.sysconf("SC_PAGE_SIZE")
    raise OSError("Current RSS is unavailable on this platform.")


def disk_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    if not path.is_dir():
        raise FileNotFoundError(path)
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())


def sample(memory, settings: dict, model_pid: int | None) -> dict:
    result: dict = {}
    missing: dict[str, str] = {}

    def measure(key, action) -> None:
        try:
            result[key] = action()
        except (OSError, ValueError) as error:
            result[key] = None
            missing[key] = str(error)

    measure("python_rss_bytes", lambda: rss_bytes(os.getpid()))
    for key, pid in (("backend_rss_bytes", settings.get("service_pid")), ("llm_rss_bytes", model_pid)):
        if pid is None:
            result[key] = None
            missing[key] = "No dedicated service PID configured."
        else:
            measure(key, lambda: rss_bytes(pid))
    index_size = getattr(memory, "index_bytes", None)
    measure("index_bytes", index_size or (lambda: None))
    if result["index_bytes"] is None:
        missing.setdefault("index_bytes", "No in-process index size measurement for this adapter.")

    storage_root = settings.get("storage_root")
    if settings["adapter"] == "qdrant" and storage_root is not None:
        measure("disk_bytes", lambda: disk_bytes(Path(storage_root) / memory.index_name))
    else:
        result["disk_bytes"] = None
        missing["disk_bytes"] = "No dedicated index directory available. Shared SQLite files are excluded."
    return {**result, "unavailable": missing, "python_pid": os.getpid(),
            "backend_pid": settings.get("service_pid"), "llm_pid": model_pid}
