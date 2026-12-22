"""Record the memory of each xdist worker when a test module ends (Linux with glibc only).

Load with ``-p memprobe``. Writes one JSON line per module to $MEMPROBE_DIR/<worker>.jsonl:
resident and swapped memory, the peak within the module, and what glibc's malloc holds,
split into memory in use and memory that was freed but not given back to the system.
"""

import ctypes
import gc
import json
import os
import pathlib
import time

import pytest

OUT = pathlib.Path(os.environ.get("MEMPROBE_DIR", "memprobe"))
START = time.time()
TENSORS_EVERY = 25  # modules between two counts of the live tensors, which take seconds
SEEN = {"modules": 0}


class _Mallinfo2(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_size_t)
        for name in "arena ordblks smblks hblks hblkhd usmblks fsmblks uordblks fordblks keepcost".split()
    ]


_libc = ctypes.CDLL("libc.so.6")
_libc.mallinfo2.restype = _Mallinfo2


def _mb(path, *keys):
    fields = dict(line.split(":", 1) for line in open(path) if ":" in line)
    return {key: int(fields[key].split()[0]) // 1024 for key in keys if key in fields}


def _live_tensors():
    """MB in distinct CPU storages that Python still reaches."""
    import torch

    seen = {}
    for obj in gc.get_objects():
        try:
            if isinstance(obj, torch.Tensor) and obj.device.type == "cpu":
                storage = obj.untyped_storage()
                seen[storage.data_ptr()] = storage.nbytes()
        except Exception:  # fake, meta and wrapper tensors have no storage to count
            continue
    return sum(seen.values()) >> 20


def _record(module):
    worker = os.environ.get("PYTEST_XDIST_WORKER", "main")
    malloc = _libc.mallinfo2()
    record = {
        "t": round(time.time() - START),
        "module": module,
        **_mb("/proc/self/status", "VmRSS", "VmSwap", "VmHWM"),
        **_mb("/proc/meminfo", "MemAvailable", "SwapFree"),
        "heap_used": malloc.uordblks >> 20,
        "heap_free": malloc.fordblks >> 20,
        "mapped": malloc.hblkhd >> 20,
    }
    if SEEN["modules"] % TENSORS_EVERY == 0:
        record["tensors"] = _live_tensors()
    SEEN["modules"] += 1
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"{worker}.jsonl", "a") as handle:
        handle.write(json.dumps(record) + "\n")
    with open("/proc/self/clear_refs", "w") as handle:
        handle.write("5")  # the next VmHWM is the peak within the next module


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_teardown(item, nextitem):
    result = yield
    if nextitem is None or nextitem.path != item.path:
        try:  # a fault in the probe must not fail a test
            _record(item.nodeid.split("::")[0])
        except Exception as error:
            print("memprobe:", repr(error))
    return result
