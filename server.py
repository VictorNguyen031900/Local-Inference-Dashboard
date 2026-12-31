#!/usr/bin/env python3
"""GPUStats — tiny local server that exposes system stats as JSON.

Run:  python3 server.py
Then open http://localhost:8000 in a browser.

Set PORT to run alongside another instance:  PORT=8001 python3 server.py

Uses only the Python standard library. GPU stats come from nvidia-smi,
CPU and memory stats from /proc, and model activity from the llama-server
that Unsloth Studio runs. A background thread samples every 2 seconds and
keeps a 10-minute history for the dashboard's activity charts.
"""

import json
import os
import shutil
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HOST = "127.0.0.1"
try:
    PORT = int(os.environ.get("PORT", "8000"))
except ValueError:
    sys.exit("PORT must be a number — e.g. PORT=8001 python3 server.py")
CPU_SAMPLE_INTERVAL = 0.2  # seconds between the two /proc/stat samples

ROOT = Path(__file__).resolve().parent

# Only these paths are served; nothing else on disk is reachable.
STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/anatomy": ("anatomy.html", "text/html; charset=utf-8"),
    "/anatomy.js": ("anatomy.js", "text/javascript; charset=utf-8"),
    "/anatomy.css": ("anatomy.css", "text/css; charset=utf-8"),
}

NVIDIA_SMI_QUERY = [
    "nvidia-smi",
    "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,"
    "power.draw,temperature.gpu",
    "--format=csv,noheader,nounits",
]

_cpu_lock = threading.Lock()


def _to_number(value):
    """Parse an nvidia-smi field; returns None for things like '[N/A]'."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def get_gpus():
    """Return one dict per NVIDIA GPU, all from a single nvidia-smi call."""
    result = subprocess.run(
        NVIDIA_SMI_QUERY,
        capture_output=True,
        text=True,
        timeout=10,
    )
    if result.returncode != 0:
        raise RuntimeError(f"nvidia-smi failed: {result.stderr.strip()}")

    gpus = []
    for line in result.stdout.strip().splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 7:
            continue
        gpus.append(
            {
                "index": int(parts[0]),
                "name": parts[1],
                "load_pct": _to_number(parts[2]),
                "mem_used_mb": _to_number(parts[3]),
                "mem_total_mb": _to_number(parts[4]),
                "power_draw_w": _to_number(parts[5]),
                "temperature_c": _to_number(parts[6]),
            }
        )
    return gpus


def _cpu_ticks():
    """(total ticks, idle ticks) from the aggregate line of /proc/stat."""
    with open("/proc/stat", encoding="utf-8") as proc_stat:
        fields = [int(value) for value in proc_stat.readline().split()[1:]]
    idle = fields[3] + (fields[4] if len(fields) > 4 else 0)
    return sum(fields), idle


def get_cpu_load_pct():
    """Overall CPU usage % measured over a short sampling window."""
    with _cpu_lock:
        total_a, idle_a = _cpu_ticks()
        time.sleep(CPU_SAMPLE_INTERVAL)
        total_b, idle_b = _cpu_ticks()
    span = total_b - total_a
    if span <= 0:
        return None
    busy = span - (idle_b - idle_a)
    return round(100.0 * busy / span, 1)


CPU_HWMON_CHIPS = ("k10temp", "coretemp", "zenpower", "k8temp")
CPU_TEMP_PREFERRED_LABELS = ("Tctl", "Tdie", "Package id 0")


def get_cpu_temp_c():
    """CPU temperature in °C from the kernel hardware monitor, or None.

    Reads /sys/class/hwmon directly (no external tools). Prefers the CPU
    chip's package sensor (Tctl / Tdie / "Package id 0"); falls back to the
    hottest sensor on the chip. None on machines without a CPU sensor.
    """
    fallback = None
    for hwmon in sorted(Path("/sys/class/hwmon").glob("hwmon*")):
        try:
            chip = (hwmon / "name").read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if chip not in CPU_HWMON_CHIPS:
            continue
        chip_max = None
        for sensor in sorted(hwmon.glob("temp*_input")):
            try:
                value = int(sensor.read_text(encoding="utf-8").strip()) / 1000.0
            except (OSError, ValueError):
                continue
            label_file = sensor.with_name(sensor.name[: -len("_input")] + "_label")
            try:
                label = label_file.read_text(encoding="utf-8").strip()
            except OSError:
                label = ""
            if label in CPU_TEMP_PREFERRED_LABELS:
                return round(value, 1)
            if chip_max is None or value > chip_max:
                chip_max = value
        if chip_max is not None and (fallback is None or chip_max > fallback):
            fallback = chip_max
    return round(fallback, 1) if fallback is not None else None


def get_memory():
    """Used/total system memory in MB, from /proc/meminfo."""
    info = {}
    with open("/proc/meminfo", encoding="utf-8") as meminfo:
        for line in meminfo:
            key, _, rest = line.partition(":")
            fields = rest.split()
            if fields:
                info[key] = int(fields[0])  # kB
    total_kb = info["MemTotal"]
    available_kb = info.get("MemAvailable", info.get("MemFree", 0))
    used_kb = max(total_kb - available_kb, 0)
    return {
        "total_mb": round(total_kb / 1024),
        "used_mb": round(used_kb / 1024),
    }


def get_process_rss_mb(pid):
    """Resident set size of a process in MB, from /proc/<pid>/status."""
    try:
        with open(f"/proc/{pid}/status", encoding="utf-8") as status_file:
            for line in status_file:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024)
    except (OSError, ValueError, IndexError):
        pass
    return None


def _nvidia_process_vram():
    """{pid: {gpu_index: mb}} from a single nvidia-smi pass; {} on error.

    Uses per-process compute-app accounting, which attributes exact VRAM to
    each pid on each GPU (so several models on one machine are separable).
    """
    vram = {}
    try:
        index_by_uuid = {}
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode != 0:
            raise RuntimeError(result.stderr.strip())
        for line in result.stdout.strip().splitlines():
            idx, _, uuid = line.partition(",")
            index_by_uuid[uuid.strip()] = int(idx.strip())

        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode != 0:
            raise RuntimeError(result.stderr.strip())
        for line in result.stdout.strip().splitlines():
            fields = [field.strip() for field in line.split(",")]
            if len(fields) != 3:
                continue
            uuid, proc_pid, used = fields
            try:
                proc_pid = int(proc_pid)
                mb = _to_number(used)
                idx = index_by_uuid.get(uuid)
            except ValueError:
                continue
            if idx is not None and mb is not None:
                vram.setdefault(proc_pid, {})
                vram[proc_pid][idx] = vram[proc_pid].get(idx, 0) + mb
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
        return {}
    return vram


def get_model_memory(pid):
    """Memory held by the model process: per-GPU VRAM and system RAM.

    VRAM comes from nvidia-smi's per-process accounting, which attributes
    exact bytes to this pid on each GPU. rss_mb is the process resident set
    — with an mmap'd model file that includes file-backed pages, so it is
    an upper bound on the process's private RAM, not a weights-only figure.
    """
    vram_by_gpu = _nvidia_process_vram().get(pid, {})
    return {"pid": pid, "vram_mb": vram_by_gpu, "rss_mb": get_process_rss_mb(pid)}


def get_all_model_memory(pids):
    """{pid: {vram_mb, vram_total_mb, rss_mb}} for several pids, one nvidia-smi
    pass. Used by the multi-instance view; pids with no GPU context get
    vram_total_mb None."""
    vram = _nvidia_process_vram()
    out = {}
    for pid in set(pids):
        by_gpu = vram.get(pid, {})
        out[pid] = {
            "vram_mb": by_gpu,
            "vram_total_mb": round(sum(by_gpu.values())) if by_gpu else None,
            "rss_mb": get_process_rss_mb(pid),
        }
    return out


SECTOR_BYTES = 512  # /proc/diskstats always counts 512-byte sectors
_disk_prev = None  # (monotonic ts, {device: (read_sectors, write_sectors)})


def _mount_for(path):
    """(device source, mount point) of the mount holding path, via /proc/mounts."""
    best = None
    try:
        with open("/proc/mounts", encoding="utf-8") as mounts:
            for line in mounts:
                fields = line.split()
                if len(fields) < 2:
                    continue
                dev = fields[0]
                mnt = fields[1].replace("\\040", " ")
                if str(path).startswith(mnt) and (best is None or len(mnt) > len(best[1])):
                    best = (dev, mnt)
    except OSError:
        pass
    return best or (None, None)


def get_storage():
    """Capacity and live I/O of the filesystem holding the project root.

    Capacity from shutil.disk_usage; read/write rates are sector-counter
    deltas from /proc/diskstats over the sampling interval (~2 s window).
    Rates are None until a second sample exists (no baseline yet).
    """
    usage = shutil.disk_usage(str(ROOT))
    device, mount = _mount_for(ROOT)
    name = device.rsplit("/", 1)[-1] if device and device.startswith("/dev/") else None

    counts = None
    try:
        counts = {}
        with open("/proc/diskstats", encoding="utf-8") as stats:
            for line in stats:
                fields = line.split()
                if len(fields) < 10:
                    continue
                # fields: major minor name reads merges rsectors ms_read
                #         writes merges wsectors ms_write ...
                counts[fields[2]] = (int(fields[5]), int(fields[9]))
    except (OSError, ValueError):
        pass

    global _disk_prev
    now = time.monotonic()
    read_mbps = write_mbps = None
    if counts and name and name in counts:
        prev = _disk_prev
        if prev and now > prev[0] and name in prev[1]:
            elapsed = now - prev[0]
            read_mbps = max(
                0.0, round((counts[name][0] - prev[1][name][0]) * SECTOR_BYTES / 1e6 / elapsed, 1)
            )
            write_mbps = max(
                0.0, round((counts[name][1] - prev[1][name][1]) * SECTOR_BYTES / 1e6 / elapsed, 1)
            )
    if counts:
        _disk_prev = (now, counts)

    return {
        "device": name,
        "mount": mount,
        "total_bytes": usage.total,
        "used_bytes": usage.used,
        "free_bytes": usage.free,
        "read_mbps": read_mbps,
        "write_mbps": write_mbps,
    }


# --- Inference metrics (Unsloth Studio's llama-server) -------------------

DISCOVERY_TTL = 60.0  # seconds; llama-server's port can change between runs
AUTH_KEY_GLOB = "llama_api_key_*"

_inference_state = {
    "target": None,     # first discovered llama-server (the "primary")
    "targets": [],      # every discovered llama-server, in scan order
    "ts": 0.0,          # when the target was last discovered
    "decoded": 0,       # last observed total of n_decoded across all slots
    "decoded_ts": 0.0,  # when that was observed (monotonic clock)
    "last_rate": None,  # most recent measured tok/s, kept for the idle display
}
_inference_lock = threading.Lock()

# Multi-instance support. Rates are tracked per server URL; VRAM is cached
# from a slow-cadence nvidia-smi pass (see _collect_sample) so the fast
# sampler never shells out to nvidia-smi itself. Both are only touched from
# the sampler thread, so no lock is needed around the caches.
_instance_lock = threading.Lock()
_instance_rates = {}    # url -> {"decoded", "decoded_ts", "last_rate"}
_instance_mem_cache = {}  # pid -> {"vram_mb", "vram_total_mb", "rss_mb"}


def _sample_instance(target, now):
    """Lightweight live summary for one llama-server (phase + decode rate).

    Used for every discovered instance so the multi-instance view is uniform.
    The primary instance's richer stats are computed separately in
    _sample_inference; this only reads /slots (cheap) and derives the rate
    from the n_decoded counter delta, exactly like _windowed_tps.
    """
    url = target["url"]
    with _instance_lock:
        st = _instance_rates.setdefault(
            url, {"decoded": 0, "decoded_ts": 0.0, "last_rate": None}
        )
    try:
        active, decoded, _slot = _get_slots(target)
    except (urllib.error.URLError, OSError, ValueError):
        return {
            "model": target["model"], "phase": "error",
            "tps": None, "active": False, "pid": target["pid"],
        }

    tps = None
    if active is not None:
        with _instance_lock:
            if (
                st["decoded_ts"] > 0
                and now > st["decoded_ts"]
                and decoded > st["decoded"]
            ):
                tps = (decoded - st["decoded"]) / (now - st["decoded_ts"])
                st["last_rate"] = tps
            st["decoded"] = decoded
            st["decoded_ts"] = now
            if tps is None and active:
                tps = st["last_rate"]

    if active is None:
        phase = "error"
    elif active:
        phase = "decoding" if decoded > 0 else "prefill"
    else:
        phase = "idle"
    return {
        "model": target["model"], "phase": phase,
        "tps": tps, "active": bool(active), "pid": target["pid"],
    }


def _read_cmdline(pid_dir):
    try:
        raw = (pid_dir / "cmdline").read_bytes()
    except OSError:
        return []
    return [arg for arg in raw.decode("utf-8", "replace").split("\0") if arg]


def _find_llama_servers():
    """Locate every llama-server process (Unsloth Studio's, or hand-launched).

    Returns a list of {"pid", "url", "key", "model", "path", "draft",
    "mmproj"} dicts in /proc scan order; empty when none is running. Several
    can run at once — e.g. comparing models — each on its own port.
    """
    api_key = None
    auth_dir = Path.home() / ".unsloth" / "studio" / "auth"
    if auth_dir.is_dir():
        key_files = sorted(
            auth_dir.glob(AUTH_KEY_GLOB),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for key_file in key_files:
            try:
                api_key = key_file.read_text(encoding="utf-8").strip()
            except OSError:
                continue
            if api_key:
                break

    servers = []
    for pid_dir in Path("/proc").glob("[0-9]*"):
        argv = _read_cmdline(pid_dir)
        if not argv or Path(argv[0]).name != "llama-server":
            continue

        port = None
        model = None
        model_path = None
        draft_path = None
        mmproj_path = None
        alias = None
        for i, arg in enumerate(argv):
            if arg == "--port" and i + 1 < len(argv):
                port = argv[i + 1]
            elif arg.startswith("--port="):
                port = arg.split("=", 1)[1]
            elif arg in ("-m", "--model") and i + 1 < len(argv):
                model = Path(argv[i + 1]).name
                model_path = argv[i + 1]
            elif arg in ("-md", "--model-draft", "--draft-model") and i + 1 < len(argv):
                draft_path = argv[i + 1]
            elif arg == "--mmproj" and i + 1 < len(argv):
                mmproj_path = argv[i + 1]
            elif arg == "--alias" and i + 1 < len(argv):
                alias = argv[i + 1]
        if port is None:
            continue

        servers.append({
            "pid": int(pid_dir.name),
            "url": f"http://127.0.0.1:{port}",
            "key": api_key,
            "model": alias or model,
            "path": model_path,
            "draft": draft_path,
            "mmproj": mmproj_path,
        })
    return servers


def _find_llama_server():
    """The first running llama-server, or None (single-instance callers)."""
    servers = _find_llama_servers()
    return servers[0] if servers else None


def _fetch(target, path):
    """GET a llama-server endpoint (authenticated); returns response text."""
    headers = {}
    if target["key"]:
        headers["Authorization"] = f"Bearer {target['key']}"
    request = urllib.request.Request(f"{target['url']}{path}", headers=headers)
    with urllib.request.urlopen(request, timeout=3) as response:
        return response.read().decode("utf-8", "replace")


def _slot_decoded(slot):
    """Tokens decoded by a slot. next_token is a dict while busy and a
    list-of-dicts while idle, so handle both shapes."""
    next_token = slot.get("next_token")
    if isinstance(next_token, dict):
        items = [next_token]
    elif isinstance(next_token, list):
        items = [item for item in next_token if isinstance(item, dict)]
    else:
        items = []
    return sum(item.get("n_decoded") or 0 for item in items)


def _get_slots(target):
    """(active, decoded_tokens, prompt_info) from /slots.

    next_token.n_decoded updates live during generation, so the delta
    between two polls gives the current tokens-per-second. prompt_info
    carries how much of the prompt came from the KV cache.
    """
    slots = json.loads(_fetch(target, "/slots"))
    active = False
    decoded = 0
    prompt = 0
    cached = 0
    n_ctx = 0
    for slot in slots:
        if slot.get("is_processing"):
            active = True
        decoded += _slot_decoded(slot)
        prompt += slot.get("n_prompt_tokens") or 0
        cached += slot.get("n_prompt_tokens_cache") or 0
        n_ctx = max(n_ctx, slot.get("n_ctx") or 0)
    return active, decoded, {
        "prompt": prompt,
        "cached": cached,
        "n_ctx": n_ctx,
    }


def _get_phase_counters(target):
    """Exact phase counters from /metrics — one fetch serves several uses.

    The prompt/predicted token-and-seconds totals give llama-server's own
    per-phase speeds (no estimation from poll intervals), and the
    speculative-decode counters give the draft acceptance rate.
    """
    counters = {
        "ptok": None,   # prompt tokens processed (uncached)
        "pcach": None,  # prompt tokens served from the KV cache
        "psec": None,   # seconds spent prefilling
        "dtok": None,   # tokens predicted
        "dsec": None,   # seconds spent decoding
        "draft": None,  # speculative draft tokens
        "acc": None,    # speculative draft tokens accepted
    }
    names = {
        "llamacpp:prompt_tokens_total": "ptok",
        "llamacpp:prompt_tokens_cached_total": "pcach",
        "llamacpp:prompt_seconds_total": "psec",
        "llamacpp:tokens_predicted_total": "dtok",
        "llamacpp:tokens_predicted_seconds_total": "dsec",
        "llamacpp:spec_decode_num_draft_tokens_total": "draft",
        "llamacpp:spec_decode_num_accepted_tokens_total": "acc",
    }
    for line in _fetch(target, "/metrics").splitlines():
        name, _, rest = line.partition(" ")
        key = names.get(name)
        if key is not None:
            counters[key] = _to_number(rest)
    return counters


def _windowed_tps(decoded, now):
    """(rate, last_rate) — tok/s over the interval since the previous
    observation, plus the most recent non-zero rate kept for idle display.

    The Prometheus gauge from /metrics is not usable here: it only holds a
    value for a split second at request completion, so we measure from the
    live n_decoded counter in /slots instead.
    """
    with _inference_lock:
        prev = _inference_state["decoded"]
        prev_ts = _inference_state["decoded_ts"]
        _inference_state["decoded"] = decoded
        _inference_state["decoded_ts"] = now
        rate = None
        dt = now - prev_ts
        if prev_ts > 0.0 and dt > 0 and decoded > prev:
            rate = (decoded - prev) / dt
            _inference_state["last_rate"] = rate
        return rate, _inference_state["last_rate"]


# --- Model anatomy (GGUF metadata) ---------------------------------------------

# The anatomy view draws the model's real structure; this comes straight
# from the GGUF metadata header. Scalar GGUF types: see the gguf spec.
_GGUF_SCALARS = {
    0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2),
    4: ("<I", 4), 5: ("<i", 4), 6: ("<f", 4), 7: ("<?", 1),
    10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8),
}

_anatomy = {"data": None, "path": None}
_anatomy_lock = threading.Lock()


def _gguf_value(fh, t, keep):
    """Read one GGUF value; unkept subtrees are skipped without materialising."""
    if t == 8:  # string
        (length,) = struct.unpack("<Q", fh.read(8))
        if keep:
            return fh.read(length).decode("utf-8", "replace")
        fh.seek(length, 1)
        return None
    if t == 9:  # array
        (et,) = struct.unpack("<I", fh.read(4))
        (n,) = struct.unpack("<Q", fh.read(8))
        if not keep:
            for _ in range(n):
                _gguf_value(fh, et, False)
            return None
        return [_gguf_value(fh, et, True) for _ in range(n)]
    fmt, size = _GGUF_SCALARS[t]
    return struct.unpack(fmt, fh.read(size))[0]


def _parse_gguf_metadata(path):
    """Read the KV metadata block from a GGUF shard (stdlib only).

    The metadata sits at the start of the file; tokenizer vocabularies are
    skipped by seeking, so this only touches the first part of the shard.
    """
    meta = {}
    with open(path, "rb") as fh:
        if fh.read(4) != b"GGUF":
            return None
        fh.read(4)  # version
        fh.read(8)  # tensor count
        (nkv,) = struct.unpack("<Q", fh.read(8))
        for _ in range(nkv):
            (klen,) = struct.unpack("<Q", fh.read(8))
            key = fh.read(klen).decode("utf-8", "replace")
            (t,) = struct.unpack("<I", fh.read(4))
            meta[key] = _gguf_value(fh, t, not key.startswith("tokenizer."))
    return meta


def _get_anatomy():
    """Model metadata for the anatomy view.

    Works for any llama.cpp GGUF model: the architecture prefix comes from
    ``general.architecture``, so qwen4exp / muse-glimmer / llama / etc. all
    parse the same way. Also notes a draft model (--model-draft) and a
    vision projector (--mmproj) when present.

    The cache is keyed on the model file path: when Studio switches models
    (llama-server restarts with a new -m), the next call re-parses.
    """
    with _anatomy_lock:
        with _inference_lock:
            target = _inference_state["target"]
        if target is None:
            target = _find_llama_server()
        path = (target or {}).get("path")
        if path and _anatomy["data"] is not None and _anatomy["path"] == path:
            return _anatomy["data"]

        data = None
        if path:
            try:
                meta = _parse_gguf_metadata(path) or {}
            except (OSError, struct.error, ValueError, KeyError):
                meta = {}
            arch = meta.get("general.architecture")
            keep = {}
            if arch:
                prefix = f"{arch}."
                for k, v in meta.items():
                    if k.startswith(prefix) or k in (
                        "general.architecture",
                        "general.name",
                        "general.size_label",
                        "general.context_length",
                        "general.file_type",
                    ):
                        keep[k] = v
            if keep:
                file_info = {}
                try:
                    st = Path(path).stat()
                    file_info = {"name": Path(path).name, "bytes": st.st_size}
                except OSError:
                    pass
                data = {
                    "model": (target or {}).get("model"),
                    "arch": arch,
                    "meta": keep,
                    "file": file_info,
                }
                # Vision projector: authoritative if the server was started
                # with --mmproj; otherwise look for mmproj-*.gguf next to the
                # model file or at the snapshot root. Note: do NOT resolve()
                # — snapshot entries are symlinks into hub/blobs/, and the
                # mmproj lives beside them inside the snapshot tree.
                data["vision"] = bool((target or {}).get("mmproj"))
                if not data["vision"]:
                    try:
                        here = Path(path).parent
                        for d in (here, here.parent):
                            if any(d.glob("mmproj*.gguf")):
                                data["vision"] = True
                                break
                    except OSError:
                        pass
                # Draft model for speculative decoding (e.g. Muse Glimmer's
                # DFlash drafter): keep just enough to label the head.
                draft_path = (target or {}).get("draft")
                if draft_path:
                    try:
                        dmeta = _parse_gguf_metadata(draft_path) or {}
                        darch = dmeta.get("general.architecture")
                        if darch:
                            data["draft"] = {
                                "model": Path(draft_path).name,
                                "arch": darch,
                                "layers": dmeta.get(f"{darch}.block_count"),
                                "context": dmeta.get(f"{darch}.context_length"),
                            }
                    except (OSError, struct.error, ValueError, KeyError):
                        pass

        _anatomy["data"] = data
        _anatomy["path"] = path
        return data


# --- Request activity log ---------------------------------------------------

MAX_REQUESTS = 50

_requests = deque(maxlen=MAX_REQUESTS)  # completed requests, oldest first
_req_state = {"open": None, "prev_active": False}
_requests_lock = threading.Lock()
_tick_counters = {"prev": None}  # previous active tick's counters (live rates)


def _track_request(target, active, decoded, live_tps, slot_info, counters):
    """Record generation requests by watching slot busy/idle transitions.

    Exact per-phase numbers come from the /metrics counters: prompt tokens
    and seconds give the prefill speed, predicted tokens and seconds give
    the true decode speed, and the wall-clock span gives end-to-end.
    """
    with _requests_lock:
        st = _req_state
        now = time.time()

        if active and not st["prev_active"]:
            # Request start: snapshot the counters as the baseline.
            base = counters
            if base is None:
                try:
                    base = _get_phase_counters(target)
                except (urllib.error.URLError, OSError, ValueError):
                    base = None
            prompt = slot_info["prompt"] if slot_info else 0
            cached = slot_info["cached"] if slot_info else 0
            st["open"] = {
                "start": now,
                "base": base,
                "tokens": 0,
                "tps": live_tps,
                "prompt_tokens": prompt,
                "fresh_prompt": 0,  # uncached tokens, from counter deltas
                "cached_ratio": (cached / prompt) if prompt else None,
                "decode_start": None,  # when n_decoded first moved off zero
            }
        elif active and st["open"] is not None:
            st["open"]["tokens"] = decoded
            st["open"]["tps"] = live_tps
            if slot_info and slot_info["prompt"]:
                st["open"]["prompt_tokens"] = slot_info["prompt"]
            base = st["open"]["base"]
            if counters and base and counters["ptok"] is not None and base.get("ptok") is not None:
                fresh = max(0, int(counters["ptok"] - base["ptok"]))
                st["open"]["fresh_prompt"] = fresh
                if counters.get("pcach") is not None and base.get("pcach") is not None:
                    cached_now = max(0, int(counters["pcach"] - base["pcach"]))
                    if fresh + cached_now > 0:
                        st["open"]["cached_ratio"] = cached_now / (fresh + cached_now)
                        st["open"]["context_tokens"] = fresh + cached_now
            if decoded > 0 and st["open"]["decode_start"] is None:
                st["open"]["decode_start"] = now
        elif not active and st["prev_active"] and st["open"] is not None:
            # Completion: exact numbers via the counter deltas.
            req = st["open"]
            tokens = req["tokens"]  # fallback: last live count seen
            prompt_tokens = req.get("fresh_prompt") or req["prompt_tokens"] or 0
            cached_ratio = req["cached_ratio"]
            context_tokens = None  # full prompt size (fresh + cached)
            prefill_tps = None
            prefill_secs = None
            decode_tps = None
            try:
                end = _get_phase_counters(target)
            except (urllib.error.URLError, OSError, ValueError):
                end = None
            if end and req["base"]:
                base = req["base"]
                if (
                    base.get("dtok") is not None
                    and end.get("dtok") is not None
                    and end["dtok"] >= base["dtok"]
                ):
                    tokens = int(end["dtok"] - base["dtok"])
                # Exact fresh (uncached) prompt count from the counter delta;
                # the slot's own cache field lags, so prefer this everywhere.
                d_tok = None
                if (
                    base.get("ptok") is not None
                    and end.get("ptok") is not None
                    and end["ptok"] >= base["ptok"]
                ):
                    d_tok = int(end["ptok"] - base["ptok"])
                    prompt_tokens = d_tok
                if (
                    base.get("psec") is not None
                    and end.get("psec") is not None
                    and d_tok is not None
                ):
                    d_sec = end["psec"] - base["psec"]
                    if d_sec > 0.001 and d_tok > 0:
                        prefill_secs = d_sec
                        prefill_tps = d_tok / d_sec
                if (
                    base.get("pcach") is not None
                    and end.get("pcach") is not None
                    and end["pcach"] >= base["pcach"]
                    and d_tok is not None
                ):
                    cached_now = int(end["pcach"] - base["pcach"])
                    if d_tok + cached_now > 0:
                        cached_ratio = cached_now / (d_tok + cached_now)
                        context_tokens = d_tok + cached_now
                if d_tok == 0 and prefill_secs is None:
                    # No prefill work at all — the prompt was fully cached.
                    cached_ratio = 1.0
                if (
                    context_tokens is None
                    and prompt_tokens > 0
                    and cached_ratio is not None
                    and cached_ratio < 0.999
                ):
                    # Cache counter didn't move; estimate the total from the
                    # fresh count and the observed reuse ratio.
                    context_tokens = int(prompt_tokens / (1 - cached_ratio))
                if (
                    base.get("dsec") is not None
                    and end.get("dsec") is not None
                    and end["dsec"] - base["dsec"] > 0.001
                ):
                    decode_tps = tokens / (end["dsec"] - base["dsec"])
            duration = now - req["start"]
            if tokens > 0 and duration > 0.5:
                # Decode average: the server's own decode-phase seconds when
                # available, else the wall-clock decode window (prefill time
                # excluded either way, so it never drags the number down).
                if decode_tps is None:
                    gen_window = (
                        now - req["decode_start"]
                        if req["decode_start"] is not None
                        else duration
                    )
                    decode_tps = tokens / max(gen_window, 0.5)
                _requests.append(
                    {
                        "start": req["start"],
                        "duration": round(duration, 1),
                        "prompt_tokens": int(prompt_tokens),
                        "prefill_tps": round(prefill_tps, 1) if prefill_tps else None,
                        "prefill_secs": round(prefill_secs, 2) if prefill_secs else None,
                        "tokens": int(tokens),
                        "avg_tps": round(decode_tps, 1),
                        "e2e_tps": round((prompt_tokens + tokens) / duration, 1),
                        "cached_ratio": cached_ratio,
                        "context_tokens": context_tokens,
                    }
                )
            st["open"] = None

        st["prev_active"] = active


# --- "AI mind" visualization feed ---------------------------------------------

# Stage events an agent (or anyone) can post to /pulse. These are real
# agent-loop events — tool calls, decisions — not inferred internals.
PULSE_STAGES = {"input", "memory", "reasoning", "knowledge", "decision", "response"}

_events = deque(maxlen=30)
_events_lock = threading.Lock()
_mind = {"payload": None}          # fast-cadence snapshot for /mind
_slot_hist = {"prompt": 0, "cached": 0, "spec": None, "n_ctx": 0}


# --- Inference sampling + history --------------------------------------------

SAMPLE_INTERVAL = 2.0  # system sample / history point cadence
FAST_INTERVAL = 0.5    # inference sampling cadence (slot state is cheap)
SLOW_EVERY = round(SAMPLE_INTERVAL / FAST_INTERVAL)
HISTORY_SECONDS = 600  # the dashboard charts the last 10 minutes
MAX_HISTORY = round(HISTORY_SECONDS / SAMPLE_INTERVAL)

_history = deque(maxlen=MAX_HISTORY)  # slim per-tick samples for the charts
_latest = {"sample": None}            # most recent full sample for /stats
_history_lock = threading.Lock()


def _sample_inference():
    """One inference sample: discovery, slot state, live rate, request log."""
    now = time.monotonic()
    with _inference_lock:
        target = _inference_state["target"]
        if target is None or now - _inference_state["ts"] >= DISCOVERY_TTL:
            servers = _find_llama_servers()
            target = servers[0] if servers else None
            _inference_state["target"] = target
            _inference_state["targets"] = servers
            _inference_state["ts"] = now
            _inference_state["decoded"] = 0
            _inference_state["decoded_ts"] = 0.0
            _inference_state["last_rate"] = None
            _tick_counters["prev"] = None
            if target is None:
                # llama-server went away — drop any half-seen request.
                with _requests_lock:
                    _req_state["open"] = None
                    _req_state["prev_active"] = False

    if target is None:
        _mind["payload"] = {
            "phase": "offline",
            "active": False,
            "tps": None,
            "cache_ratio": None,
            "spec_accept": None,
            "error": "llama-server not running",
        }
        return {
            "found": False,
            "model": None,
            "active": False,
            "phase": "offline",
            "live_tps": None,
            "last_tps": None,
            "live_prefill_tps": None,
            "prompt_tokens": None,
            "error": "llama-server not running",
            "instances": [],
        }

    active = None
    decoded = 0
    error = None
    try:
        active, decoded, slot_info = _get_slots(target)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        error = str(exc)
        slot_info = None
        # Server may have restarted on a new port — force re-discovery.
        with _inference_lock:
            _inference_state["ts"] = 0.0

    live_tps, last_tps = (None, None)
    live_prefill_tps = None
    if active is not None:
        live_tps, last_tps = _windowed_tps(decoded, now)

        # One /metrics fetch per active tick feeds the request log, the
        # live prefill rate and the speculative-decode acceptance rate.
        counters = None
        if active:
            try:
                counters = _get_phase_counters(target)
            except (urllib.error.URLError, OSError, ValueError):
                pass

        # Live prefill speed: prompt tokens processed per second of prompt
        # time between the last two ticks (server's own clocks, exact).
        if counters and active and decoded == 0 and _tick_counters["prev"]:
            prev = _tick_counters["prev"]
            try:
                d_tok = counters["ptok"] - prev["ptok"]
                d_sec = counters["psec"] - prev["psec"]
            except TypeError:
                d_tok = d_sec = 0
            if d_tok and d_sec and d_sec > 0.001 and d_tok > 0:
                live_prefill_tps = d_tok / d_sec

        _tick_counters["prev"] = counters if active else None

        _track_request(target, active, decoded, live_tps, slot_info, counters)

        if slot_info and slot_info["prompt"] > 0:
            _slot_hist["prompt"] = slot_info["prompt"]
            _slot_hist["cached"] = slot_info["cached"]
        if slot_info and slot_info["n_ctx"]:
            _slot_hist["n_ctx"] = slot_info["n_ctx"]
        if counters and counters["draft"] and counters["acc"] is not None:
            _slot_hist["spec"] = counters["acc"] / counters["draft"]

    phase = "idle"
    if active:
        phase = "decoding" if decoded > 0 else "prefill"
    _mind["payload"] = {
        "phase": phase,
        "active": bool(active),
        "tps": live_tps,
        "cache_ratio": (
            _slot_hist["cached"] / _slot_hist["prompt"] if _slot_hist["prompt"] else None
        ),
        "spec_accept": _slot_hist["spec"],
        "prefill_tps": live_prefill_tps,
        "context_window": _slot_hist["n_ctx"] or None,
        "error": error,
    }

    # Per-instance summaries for the multi-instance view. The primary reuses
    # the rich stats computed above; any additional servers get a light /slots
    # poll. VRAM comes from the slow-cadence cache filled in _collect_sample.
    with _inference_lock:
        targets = list(_inference_state["targets"])
    if not targets and target is not None:
        targets = [target]
    instances = []
    if targets:
        instances.append({
            "model": target["model"],
            "phase": phase,
            "tps": live_tps if live_tps is not None else last_tps,
            "active": bool(active),
            "pid": target["pid"],
            "primary": True,
        })
        for extra in targets[1:]:
            summary = _sample_instance(extra, now)
            summary["primary"] = False
            instances.append(summary)
    for inst in instances:
        mem_info = _instance_mem_cache.get(inst["pid"])
        inst["vram_total_mb"] = mem_info["vram_total_mb"] if mem_info else None
        inst["rss_mb"] = mem_info["rss_mb"] if mem_info else None

    return {
        "found": True,
        "model": target["model"],
        "active": bool(active),
        "phase": phase,
        "live_tps": live_tps,
        "last_tps": last_tps,
        "live_prefill_tps": live_prefill_tps,
        "prompt_tokens": _slot_hist["prompt"] or None,
        "error": error,
        "instances": instances,
    }


def _collect_sample(inference=None):
    """One full system sample: GPUs, CPU, memory, inference + history point."""
    if inference is None:
        inference = _sample_inference()
    try:
        gpus = get_gpus()
        gpu_error = None
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        gpus = []
        gpu_error = str(exc)

    cpu = get_cpu_load_pct()  # includes the 0.2 s sampling window
    cpu_temp = get_cpu_temp_c()
    mem = get_memory()
    storage = get_storage()

    # Attribute model memory to the llama-server process(es). The primary's
    # per-GPU figure feeds the Memory/GPU cards; the full pid map is cached
    # for the multi-instance view (read by the fast sampler, never fetched
    # there). Both run at this slow cadence so nvidia-smi is not shelled out
    # on every fast tick.
    with _inference_lock:
        targets = list(_inference_state["targets"])
        pid = (_inference_state["target"] or {}).get("pid")
    mem["model"] = get_model_memory(pid) if pid else None
    pids = [t["pid"] for t in targets if t.get("pid")]
    global _instance_mem_cache
    _instance_mem_cache = get_all_model_memory(pids) if pids else {}

    slim = {
        "t": time.time(),
        "g": [gpu["load_pct"] for gpu in gpus],
        "tps": inference.get("live_tps"),
        "act": bool(inference.get("active")),
    }
    sample = {
        "gpus": gpus,
        "gpu_error": gpu_error,
        "cpu_load_pct": cpu,
        "cpu_temp_c": cpu_temp,
        "memory": mem,
        "storage": storage,
        "inference": inference,
    }

    with _history_lock:
        _history.append(slim)
        _latest["sample"] = sample


def _sampler_loop():
    tick = 0
    while True:
        started = time.monotonic()
        try:
            # Slot state is a cheap HTTP call, so inference is sampled at
            # the fast cadence; the full system sample (and a history
            # point) follows every SAMPLE_INTERVAL seconds.
            inference = _sample_inference()
            if tick % SLOW_EVERY == 0:
                _collect_sample(inference)
            else:
                with _history_lock:
                    if _latest["sample"] is not None:
                        _latest["sample"] = {
                            **_latest["sample"],
                            "inference": inference,
                        }
            tick += 1
        except Exception as exc:  # never let one bad tick kill sampling
            print(f"sampler error: {exc}", file=sys.stderr)
        time.sleep(max(0.0, FAST_INTERVAL - (time.monotonic() - started)))


def _build_payload():
    """Latest sample plus the rolling history and request log."""
    with _history_lock:
        sample = _latest["sample"]
        history = list(_history)
    with _requests_lock:
        requests = {
            "completed": list(_requests),
            "open": dict(_req_state["open"]) if _req_state["open"] else None,
        }
    if sample is None:
        return {"ready": False, "history": history, "requests": requests}
    return {**sample, "ready": True, "history": history, "requests": requests}


class StatsHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/stats":
            self._send_stats()
            return
        if path == "/mind":
            self._send_mind()
            return
        if path == "/anatomy-data":
            self._send_anatomy()
            return
        if path == "/brain":
            # Retired symbolic view -> anatomy view.
            self.send_response(302)
            self.send_header("Location", "/anatomy")
            self.end_headers()
            return

        entry = STATIC_FILES.get(path)
        if entry is None:
            self.send_error(404, "Not found")
            return

        filename, content_type = entry
        try:
            body = (ROOT / filename).read_bytes()
        except OSError:
            self.send_error(500, "Cannot read file")
            return

        self._send(200, content_type, body)

    def _send_stats(self):
        body = json.dumps(_build_payload()).encode("utf-8")
        self._send(200, "application/json", body)

    def _send_anatomy(self):
        data = _get_anatomy()
        if data is None:
            self.send_error(503, "model metadata unavailable")
            return
        body = json.dumps(data).encode("utf-8")
        self._send(200, "application/json", body)

    def _send_mind(self):
        with _history_lock:
            sample = _latest["sample"]
        with _events_lock:
            events = list(_events)
        with _requests_lock:
            open_req = _req_state["open"]
            payload_requests = {
                "completed": list(_requests)[-30:],
                "open": (
                    {k: v for k, v in open_req.items() if k != "base"}
                    if open_req
                    else None
                ),
            }
        payload = dict(_mind["payload"] or {"phase": "unknown", "active": False})
        payload["gpu_load"] = (
            [g.get("load_pct") for g in sample["gpus"]] if sample else []
        )
        payload["events"] = events
        payload["requests"] = payload_requests
        # Let the page detect model switches (Studio restarts llama-server
        # with a new -m) without waiting for the anatomy poll.
        with _inference_lock:
            payload["model_path"] = (_inference_state["target"] or {}).get("path")
        body = json.dumps(payload).encode("utf-8")
        self._send(200, "application/json", body)

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        if path != "/pulse":
            self.send_error(404, "Not found")
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            data = json.loads(self.rfile.read(length) or b"{}")
        except (ValueError, OSError):
            self.send_error(400, "Bad request")
            return
        stage = str(data.get("stage", ""))
        if stage not in PULSE_STAGES:
            self.send_error(400, "unknown stage")
            return
        detail = str(data.get("detail", ""))[:120]
        with _events_lock:
            _events.append({"t": time.time(), "stage": stage, "detail": detail})
        self.send_response(204)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _send(self, status, content_type, body):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        pass  # keep the console quiet while the page polls every 2 s


def main():
    _collect_sample()  # first sample, so /stats has data immediately
    threading.Thread(target=_sampler_loop, daemon=True).start()

    try:
        server = ThreadingHTTPServer((HOST, PORT), StatsHandler)
    except OSError:
        sys.exit(f"port {PORT} already in use — try: PORT={PORT + 1} python3 server.py")
    print(f"GPUStats serving on http://{HOST}:{PORT}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
