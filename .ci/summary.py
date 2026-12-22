"""summary.py <directory>: the probe's numbers for a job, as Markdown."""
import json, pathlib, re, statistics, sys

root = pathlib.Path(sys.argv[1])
workers = {p.stem: [json.loads(l) for l in p.read_text().splitlines()] for p in sorted(root.glob("*.jsonl"))}
held = lambda r: r["VmRSS"] + r["VmSwap"]
times = sorted({r["t"] for rows in workers.values() for r in rows})
def at(rows, t):
    past = [r for r in rows if r["t"] <= t]
    return past[-1] if past else None
both = [(sum(held(r) for r in now), t) for t in times if all(now := [at(rows, t) for rows in workers.values()])]
print(f"Both workers together, at module ends: most held {max(both)[0]} MB at {max(both)[1]} s, median {statistics.median(b for b, _ in both):.0f} MB")
log = (root / "system.log").read_text() if (root / "system.log").exists() else ""
rows = [tuple(map(int, m)) for m in re.findall(r"available (\d+) swap used (\d+)", log)]
stall = [float(m) for m in re.findall(r"avg60=([\d.]+)", log)]
if rows: print(f"\nMachine, every 20 s: least available {min(a for a, _ in rows)} MB, most swap {max(s for _, s in rows)} MB, share of time stalled on memory (60 s mean) up to {max(stall, default=0)}%")
print("\nworker | modules | seconds | most held | peak resident | malloc free, most | malloc free at the end | tensors, last count\n---|---|---|---|---|---|---|---")
for name, rows in workers.items():
    last = [r["tensors"] for r in rows if "tensors" in r]
    print(name, len(rows), rows[-1]["t"], max(map(held, rows)), max(r["VmHWM"] for r in rows), max(r["heap_free"] for r in rows), rows[-1]["heap_free"], last[-1] if last else "", sep=" | ")
print("\nhighest peak within a module | worker | peak MB | held before | end s\n---|---|---|---|---")
peaks = [(r["VmHWM"], r["module"], name, held(rows[i - 1]) if i else 0, r["t"]) for name, rows in workers.items() for i, r in enumerate(rows)]
for peak, module, name, before, t in sorted(peaks, reverse=True)[:12]: print(module, name, peak, before, t, sep=" | ")
