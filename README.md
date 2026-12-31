# Local-Inference-Dashboard

A local dashboard for watching GPU hardware and a local LLM inference server
work in real time — plus an **anatomy view** that draws the model's *real*
architecture (parsed from its GGUF metadata) with live server signals driving
the motion.

Built for a 3× RTX 2080 Ti rig running [Unsloth Studio](https://unsloth.ai)'s
`llama-server`, but anything that works with a local llama-server and
`nvidia-smi` is fine.

## Requirements

- Python 3 (standard library only — **zero dependencies**, no Node, no pip installs)
- Linux with `nvidia-smi` on PATH
- A running local `llama-server` (Unsloth Studio starts one automatically)

## Run

```bash
python3 server.py
```

Then open <http://localhost:8000>. The server binds to `127.0.0.1` only —
nothing is exposed to the network.

To run a second instance alongside the first, set `PORT`:

```bash
PORT=8001 python3 server.py   # → http://localhost:8001
```

## Pages

### `/` — Dashboard

- **GPU cards** — per-GPU load, VRAM used/total, power draw, temperature
- **CPU & memory** — system load and RAM usage
- **Inference** — prefill / decode / generation speeds (tok/s) with a live
  phase pill (prefill · decoding · idle)
- **Activity charts** — 10-minute rolling window: token-rate area chart and
  per-GPU load lines (canvas, no chart libraries)
- **Request log** — every generation the server sees: prompt size, fresh vs
  cached tokens, prefill and decode rates, end-to-end tok/s, duration

### `/anatomy` — Identity & live flow

Two registers, one page — designed to work with **any** local llama.cpp
model, MoE or dense:

- **Identity card** (left) — a static spec sheet parsed from the model's GGUF
  metadata: name, architecture, layer count, MoE configuration (`256 → 8 per
  token`) or *dense*, attention layout (recurrent / sliding-window / uniform,
  Q vs KV head counts, sparse indexers), max context, model file + size,
  draft head (built-in MTP or an external drafter like DFlash), and vision
  projector. Facts the metadata doesn't declare render as `—` — nothing is
  invented.
- **Flow pipeline** (center) — the inference pipeline as it actually runs,
  with **no structural assumptions**, so it renders identically for every
  model:
  - **Context bar** — the runtime window as resident tokens: blue = KV-cached
    (skipped, no recompute), green = fresh, with per-turn growth ticks.
  - **Ingestion** — fresh tokens stream into the model at the *measured*
    prefill rate; the cached prefix visibly does no work (KV-cache reuse).
  - **Model box** — a labeled *black box* showing only the real phase
    (`ingesting` / `producing` / `idle`) and live rates. It is deliberately
    not drawn with internals, because internals are not observable.
  - **Production** — tokens stream out at the real decode rate with a live
    per-request counter, plus the autoregressive return loop (1 orbit =
    10 tokens).
- **Right rail** — live signals (prefill / decode / e2e tok/s, cache reuse,
  spec acceptance, GPU load) and the agent-event chips.
- **Bottom ribbon** — recent generations as prefill▸decode bars, width
  proportional to time.

Switching models in Studio is handled automatically: the metadata cache is
keyed on the model file path, and the page re-parses as soon as `/mind`
reports a new path. Verified against real metadata for `qwen4exp` (Qwen4-35B,
MoE + recurrent), `muse-glimmer` (dense + sliding window + DFlash drafter),
`gemma4` (dense + sliding + vision + MTP draft), `nemochonk` (512-expert MoE),
and a no-layer-count image model (graceful `—` rows).

**Honesty note:** the card is parsed facts and the flow is driven by real
measurements — but neither is a map of internal activations or "thoughts",
which cannot be observed from outside the server. The page says so itself.

## HTTP API

The dashboard's own server (port 8000):

| Endpoint | Method | Purpose |
|---|---|---|
| `/stats` | GET | Latest sample + 10-min history + request log |
| `/mind` | GET | Fast (500 ms) snapshot: phase, live tok/s, cache/spec ratios, context window, events, requests |
| `/anatomy-data` | GET | Parsed GGUF metadata for the anatomy view (cached per model path; 503 if the model can't be read) |
| `/pulse` | POST | `{"stage": "...", "detail": "..."}` — stage events for the agent ribbon (`input`, `memory`, `reasoning`, `knowledge`, `decision`, `response`) |
| `/demo?tokens=N` | GET | Fires a throwaway generation (50–4000 tokens) so the views have activity to show |
| `/brain` | GET | Retired symbolic view — redirects to `/anatomy` |

The dashboard discovers the llama-server by scanning `/proc` for its command
line (port, model, alias, `--mmproj`, `--model-draft`) and reads the API key
from `~/.unsloth/studio/auth/`. Discovery is cached for 60 s and re-run
automatically on fetch failure.

## How it samples

One background sampler thread, two cadences:

- **Fast (0.5 s)** — inference state only: slot activity, token counters from
  `/slots`, per-phase speeds from `/metrics` counters. Cheap enough to feel
  live.
- **Slow (2 s)** — full system sample: `nvidia-smi`, `/proc/stat`, `/proc/meminfo`;
  appended to a 300-point history (10 minutes).

Exact per-request figures (prefill tok/s, decode tok/s, cache reuse, spec
acceptance) come from *counter deltas* on llama-server's `/metrics` — not from
slot fields, which lag or misreport under some conditions.

## Files

```
server.py     backend: discovery, sampler, history, request log, all endpoints
index.html    dashboard page
app.js        dashboard rendering + charts
style.css     dashboard styles
anatomy.html  anatomy view page
anatomy.js    anatomy renderer (canvas, no libraries)
anatomy.css   anatomy styles
```

## Limitations

- `llama-server` runs with `--parallel 1` (single slot), so any generation —
  including `/demo` — queues behind whatever is already running.
- Sub-second requests can be under-recorded at the 0.5 s sampling cadence.
- Expert-routing visualization (which of the 256 experts fire per token) is
  deliberately not included: it would require patching llama.cpp, and an
  unpatched view would be fiction.