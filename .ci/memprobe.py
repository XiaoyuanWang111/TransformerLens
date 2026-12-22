"""Record what each xdist worker still holds when a test module ends (Linux only).

Load with ``-p memprobe``. Writes one JSON line per module to $MEMPROBE_DIR/<worker>.jsonl.
"""

import gc
import json
import os
import pathlib
import time

import pytest

OUT = pathlib.Path(os.environ.get("MEMPROBE_DIR", "memprobe"))
START = time.time()
FIXTURES = {}


def _kb(path, *keys):
    fields = dict(line.split(":", 1) for line in open(path) if ":" in line)
    return {key: int(fields[key].split()[0]) // 1024 for key in keys if key in fields}


def _live_tensors():
    """Bytes in distinct CPU storages that Python still reaches, and the largest ones."""
    import torch

    seen = {}
    for obj in gc.get_objects():
        try:
            if isinstance(obj, torch.Tensor) and obj.device.type == "cpu":
                storage = obj.untyped_storage()
                seen[storage.data_ptr()] = (storage.nbytes(), str(tuple(obj.shape)))
        except Exception:  # fake, meta and wrapper tensors have no storage to count
            continue
    total = sum(size for size, _ in seen.values())
    return total >> 20, sorted(seen.values(), reverse=True)[:5]


def _module_mb(value):
    try:
        return sum({p.data_ptr(): p.nbytes for p in value.parameters()}.values()) >> 20
    except Exception:
        return None


@pytest.hookimpl(tryfirst=True)
def pytest_fixture_setup(fixturedef, request):
    if fixturedef.scope != "function":
        FIXTURES[id(fixturedef)] = fixturedef


def _live_fixtures():
    """Fixtures above function scope that are still cached, with the size of the model they hold."""
    live = []
    for fixture in FIXTURES.values():
        if fixture.cached_result is not None:
            size = _module_mb(fixture.cached_result[0])
            if size:
                live.append((size, fixture.scope, fixture.argname, fixture.baseid))
    return sorted(live, reverse=True)[:12]


def _write(record):
    worker = os.environ.get("PYTEST_XDIST_WORKER", "main")
    OUT.mkdir(parents=True, exist_ok=True)
    record = {"t": round(time.time() - START), "worker": worker, **record}
    record.update(_kb("/proc/self/status", "VmRSS", "VmSwap", "VmHWM"))
    record.update(_kb("/proc/meminfo", "MemAvailable", "SwapFree"))
    with open(OUT / f"{worker}.jsonl", "a") as handle:
        handle.write(json.dumps(record) + "\n")


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_teardown(item, nextitem):
    result = yield
    if nextitem is None or nextitem.path != item.path:
        record = {"module": item.nodeid.split("::")[0]}
        try:  # a fault in the probe must not fail a test
            gc.collect()
            record["tensors"], record["largest"] = _live_tensors()
            record["fixtures"] = _live_fixtures()
        except Exception as error:
            record["probe_error"] = repr(error)
        _write(record)
    return result
