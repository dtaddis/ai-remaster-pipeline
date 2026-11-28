"""Apply a Windows CPU bandwidth limit to ARP and its future child processes."""

from __future__ import annotations

import ctypes
import os
from ctypes import wintypes

_job_handle = None


def cpu_limit_percent(value: str) -> int:
    text = str(value).strip()
    if not text.isascii() or not text.isdecimal() or len(text) > 3 or not 1 <= int(text) <= 100:
        raise ValueError("The CPU limit must be a whole percentage from 1 to 100.")
    return int(text)


def limit_cpu_on_windows(percent: int) -> None:
    """Assign this GUI process to a hard-cap job so its children share the same budget."""
    if os.name != "nt" or percent == 100:
        return

    class CpuRateControl(ctypes.Structure):
        _fields_ = [("ControlFlags", wintypes.DWORD), ("CpuRate", wintypes.DWORD)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel.SetInformationJobObject.restype = wintypes.BOOL
    kernel.GetCurrentProcess.argtypes = []
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL

    job = kernel.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    # JobObjectCpuRateControlInformation = 15; ENABLE (0x1) | HARD_CAP (0x4).
    # Windows expresses the rate in hundredths of one percent.
    control = CpuRateControl(0x1 | 0x4, percent * 100)
    if not kernel.SetInformationJobObject(job, 15, ctypes.byref(control), ctypes.sizeof(control)):
        error = ctypes.WinError(ctypes.get_last_error())
        kernel.CloseHandle(job)
        raise error
    if not kernel.AssignProcessToJobObject(job, kernel.GetCurrentProcess()):
        error = ctypes.WinError(ctypes.get_last_error())
        kernel.CloseHandle(job)
        raise error
    global _job_handle
    _job_handle = job
