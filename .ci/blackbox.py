"""Record the machine second by second, and report it over a path of its own (fork only, Linux, root).

A lost runner takes the step log with it. This process stays out of the way of that: its memory is locked, the
OOM killer skips it, and it sends its last minutes to a check run on the commit directly, without the runner agent.
If the network stops while the machine lives, it notes the state of the network devices, takes the accelerated
(virtual function) device down so that traffic falls back to the synthetic one, and reports once it is back.

blackbox.py <name> <directory> <seconds between reports>
"""

import collections
import ctypes
import http.client
import json
import os
import re
import subprocess
import sys
import threading
import time

NAME, OUT, INTERVAL = sys.argv[1], sys.argv[2], float(sys.argv[3])
REPO, SHA, TOKEN = os.environ["REPO"], os.environ["SHA"], os.environ["TOKEN"]
START = time.time()
LINES = collections.deque(maxlen=1500)
FILE = open(f"{OUT}/blackbox.log", "a", buffering=1)
urgent = threading.Event()


def note(kind, text):
    line = f"{time.strftime('%H:%M:%S', time.gmtime())} {time.time() - START:6.0f} {kind} {text}"
    LINES.append(line)
    try:
        FILE.write(line + "\n")
    except OSError:
        pass


def numbers(path):
    fields = {}
    for line in open(path):
        parts = line.replace(":", " ").split()
        if len(parts) > 1 and parts[1].isdigit():
            fields[parts[0]] = int(parts[1])
    return fields


def full_stall(what):
    try:
        text = open(f"/proc/pressure/{what}").read()
        return re.search(r"full avg10=([\d.]+)", text).group(1)
    except (OSError, AttributeError):
        return "-"


def processes():
    """Resident/swapped MB and state of the agent's processes and of the two largest others."""
    agent, rest = [], []
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            status = open(f"/proc/{pid}/status").read()
        except OSError:
            continue
        get = lambda key: re.search(rf"^{key}:\s+(\S+)", status, re.M)
        if not get("VmRSS"):
            continue
        name, state = get("Name").group(1), get("State").group(1)
        rss, swap = int(get("VmRSS").group(1)) >> 10, int(get("VmSwap").group(1)) >> 10
        if re.match(r"Runner|hosted|provjob", name):
            agent.append(f"{name[:12]}={rss}/{swap}{state}")
        else:
            rest.append((rss, swap, state))
    rest.sort(reverse=True)
    return " ".join(f"{r}/{s}{c}" for r, s, c in rest[:2]), " ".join(sorted(agent))


def flying():
    """Requests in flight per disk that has any."""
    rows = (line.split() for line in open("/proc/diskstats"))
    return ",".join(f"{r[2]}={r[11]}" for r in rows if r[11] != "0") or "-"


def dissect(delta):
    """The kernel makes no progress: say what it is doing. Reads /proc only, since nothing new can start now."""
    note("D", "vmstat in this second: " + " ".join(f"{k}={v}" for k, v in delta.items() if v))
    zone = ""
    for line in open("/proc/zoneinfo"):
        parts = line.split()
        if line.startswith("Node"):
            zone = parts[-1]
        elif parts[0] in ("pages", "min", "low", "high", "nr_free_cma") or re.match(r"nr_(zone_)?(in)?active|nr_writeback|nr_isolated|nr_zspages", parts[0]):
            note("D", f"zone {zone} {' '.join(parts)}")
    for path in ("/proc/buddyinfo", "/proc/swaps", "/proc/diskstats"):
        for line in open(path):
            if " loop" not in line:
                note("D", " ".join(line.split()))
    stacks = collections.Counter()
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            for task in os.listdir(f"/proc/{pid}/task"):
                state = open(f"/proc/{pid}/task/{task}/stat").read()
                name, state = re.search(r"\((.*)\) (\S)", state).groups()
                if state == "D" or name.startswith(("kswapd", "kcompactd", "hog")):
                    stack = open(f"/proc/{pid}/task/{task}/stack").read()
                    frames = " < ".join(l.split()[-1].split("+")[0] for l in stack.splitlines()[:28])
                    stacks[f"{re.sub(r'[0-9:/]+.*', '', name)} {state} {frames}"] += 1
        except (OSError, AttributeError):
            continue
    for stack, count in stacks.most_common(40):
        note("D", f"{count}x {stack}"[:900])


def sample():
    before, net_before, available = numbers("/proc/vmstat"), None, collections.deque(maxlen=4)
    stuck = 0
    while True:
        began = time.time()
        try:
            mem, now = numbers("/proc/meminfo"), numbers("/proc/vmstat")
            delta = lambda key: now.get(key, 0) - before.get(key, 0)
            stalls = sum(delta(key) for key in now if key.startswith("allocstall"))
            net = sum(int(l.split()[1]) for l in open("/proc/net/dev") if re.match(r"\s*(eth|en)", l))
            top, agent = processes()
            try:  # MB stored, MB of memory it takes
                stat = open("/sys/block/zram0/mm_stat").read().split()
                zram = f"{int(stat[0]) >> 20}/{int(stat[2]) >> 20}"
            except OSError:
                zram = "-"
            note(
                "S",
                f"free {mem['MemFree'] >> 10} avail {mem['MemAvailable'] >> 10} swapfree {mem['SwapFree'] >> 10} "
                f"wb {mem['Writeback'] >> 10} in {delta('pswpin') >> 8} out {delta('pswpout') >> 8} "
                f"maj {delta('pgmajfault')} stall {stalls} oom {delta('oom_kill')} "
                f"psi {full_stall('memory')}/{full_stall('io')} rx {0 if net_before is None else (net - net_before) >> 10} "
                f"zram {zram} fly {flying()} scan {(delta('pgscan_direct') + delta('pgscan_kswapd')) >> 8} "
                f"steal {(delta('pgsteal_direct') + delta('pgsteal_kswapd')) >> 8} | {top} | {agent}",
            )
            stuck = stuck + 1 if stalls > 100 and not delta("pswpout") + delta("pswpin") else 0
            if stuck in (5, 6, 60):
                dissect({key: delta(key) for key in now})
                urgent.set()
            available.append(mem["MemAvailable"] >> 10)
            if available[0] - available[-1] > 1500 or delta("oom_kill"):
                urgent.set()
            before, net_before = now, net
        except Exception as error:
            note("X", f"sample: {error!r}")
        time.sleep(max(0.05, 1 - (time.time() - began)))


def kernel():
    with open("/dev/kmsg", "rb", buffering=0) as log:
        os.lseek(log.fileno(), 0, os.SEEK_END)
        while True:
            try:
                head, _, text = os.read(log.fileno(), 8192).decode(errors="replace").partition(";")
            except BrokenPipeError:  # the ring buffer went on without us
                continue
            if "audit" in text or "apparmor" in text:
                continue
            note("K", text.splitlines()[0][:300])
            urgent.set()


def journal():
    units = ["-u", "systemd-oomd", "-u", "hosted-compute-agent", "-u", "systemd-networkd", "-t", "systemd"]
    run = subprocess.Popen(["journalctl", "-f", "-n0", "-ocat", *units], stdout=subprocess.PIPE, text=True)
    for line in run.stdout:
        note("J", line.strip()[:200])


def call(method, path, body):
    connection = http.client.HTTPSConnection("api.github.com", timeout=10)
    try:
        headers = {"Authorization": f"Bearer {TOKEN}", "User-Agent": "blackbox", "Accept": "application/json"}
        connection.request(method, f"/repos/{REPO}/check-runs{path}", json.dumps(body), headers)
        response = connection.getresponse()
        text = response.read()
        if response.status >= 300:
            raise RuntimeError(f"HTTP {response.status} {text[:120]!r}")
        return json.loads(text)
    finally:
        connection.close()


def shell(command):
    try:
        done = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=20)
        for line in (done.stdout + done.stderr).splitlines()[-60:]:
            note("N", line[:300])
    except Exception as error:
        note("N", f"{command}: {error!r}")


def revive():
    note("N", "no report got through for a minute: state of the network, then the synthetic path")
    shell("ip -s link; ip route; ethtool -S eth0 | grep -iv ': 0$'")
    shell("for d in /sys/class/net/*; do [ -e $d/master ] && ip link set $(basename $d) down; done; ip -br link")


def body():
    text = "\n".join(LINES)[-60000:]
    return {"output": {"title": f"last report {time.strftime('%H:%M:%S', time.gmtime())}", "summary": "Fork only.", "text": "```\n" + text + "\n```"}}


def report():
    run, failures, last = None, 0, time.time()
    while True:
        urgent.wait(timeout=max(1, (10 if failures else INTERVAL) - (time.time() - last)))
        time.sleep(max(0, min(INTERVAL, 20) - (time.time() - last)))
        urgent.clear()
        last = time.time()
        finished = os.path.exists(f"{OUT}/finished")
        try:
            if run is None:
                run = call("POST", "", {"name": f"blackbox {NAME}", "head_sha": SHA, "status": "in_progress"} | body())["id"]
            else:
                call("PATCH", f"/{run}", body() | ({"status": "completed", "conclusion": "neutral"} if finished else {}))
                if finished:
                    return
            if failures:
                note("N", f"report through again after {failures} failures")
            failures = 0
        except Exception as error:
            failures += 1
            note("X", f"report: {error!r}")
            if failures == 5 and not isinstance(error, RuntimeError):
                revive()


open("/proc/self/oom_score_adj", "w").write("-1000")
os.sched_setscheduler(0, os.SCHED_RR, os.sched_param(10))
if ctypes.CDLL("libc.so.6").mlockall(3):
    note("X", "mlockall failed")
note("N", os.uname().release)
shell("ip -br link; systemctl is-active systemd-oomd; swapon --show; sysctl vm.swappiness vm.min_free_kbytes")
shell("cat /sys/class/dmi/id/sys_vendor /sys/class/dmi/id/product_name; zramctl; cat /proc/cmdline")
shell("grep -sH . /sys/block/zram0/comp_algorithm /sys/block/zram0/mm_stat /sys/kernel/mm/lru_gen/* /sys/module/zswap/parameters/*")
shell("grep -sH . /sys/kernel/mm/transparent_hugepage/enabled /sys/kernel/mm/transparent_hugepage/hugepages-*/enabled")
shell("lsblk -o NAME,TYPE,SIZE,MODEL,SCHED,MOUNTPOINTS; findmnt -no SOURCE,FSTYPE,OPTIONS -T /mnt/swapfile")
for job in (sample, kernel, journal):
    threading.Thread(target=job, daemon=True).start()
report()
