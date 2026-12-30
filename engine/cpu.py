"""ISA levels supported by this process, highest first. Never infer optional instructions from a CPU name."""

import ctypes
import os
from pathlib import Path
import platform
import subprocess
import sys


def _darwin_flag(name):
    result = subprocess.run(["/usr/sbin/sysctl", "-n", name], capture_output=True)
    return result.returncode == 0 and result.stdout.strip() == b"1"


def _linux_flags():
    try:
        lines = Path("/proc/cpuinfo").read_text().splitlines()
    except OSError:
        return set()
    flags = [
        set(v.split())
        for k, sep, v in (line.partition(":") for line in lines)
        if sep and k.strip() in ("flags", "Features")
    ]
    return set.intersection(*flags) if flags else set()


def profiles():
    if sys.platform not in ("linux", "darwin") or sys.byteorder != "little" or sys.maxsize < 2**32:
        raise RuntimeError("requires 64-bit little-endian Linux or macOS")
    arch = platform.machine().lower()
    result = []
    if arch in ("aarch64", "arm64"):
        if sys.platform == "darwin":
            neon, dot = True, _darwin_flag("hw.optional.arm.FEAT_DotProd")
        else:
            getauxval = getattr(ctypes.CDLL(None), "getauxval", None)
            if getauxval:
                getauxval.argtypes = [ctypes.c_ulong]
                getauxval.restype = ctypes.c_ulong
                hwcap = getauxval(16)  # AT_HWCAP
                # Linux SDOT builds also enable Armv8.2-A CRC32, LSE and RDM.
                required = (1 << 7) | (1 << 8) | (1 << 12) | (1 << 20)
                neon, dot = bool(hwcap & (1 << 1)), hwcap & required == required
            else:
                flags = _linux_flags()
                neon = "asimd" in flags
                dot = {"crc32", "atomics", "asimdrdm", "asimddp"} <= flags
        if neon:
            if dot:
                result.append("sdot")
            result.append("neon")
    elif arch in ("x86_64", "amd64"):
        if sys.platform == "darwin":
            avx = _darwin_flag("hw.optional.avx2_0") and _darwin_flag("hw.optional.fma")
        else:
            avx = {"avx", "avx2", "fma"} <= _linux_flags()
        if avx:
            result.append("avx2")
    else:
        raise RuntimeError(f"unsupported CPU architecture: {arch}")
    return result + ["portable"]


def available_cpus():
    if hasattr(os, "sched_getaffinity"):
        return os.sched_getaffinity(0)
    return set(range(os.cpu_count() or 1))
