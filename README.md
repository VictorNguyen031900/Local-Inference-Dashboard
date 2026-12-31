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

### `/anatomy` — Live model structure

The model's actual anatomy, not a metaphor:

- **Layer stack** — the real layers from the GGUF metadata (e.g. 41 for
  Qwen4-35B-A3B), colored by attention type: recurrent/linear, sliding-window,
  or full. MoE blocks are marked with the real expert counts (`256→8`) and a
  shared-expert sliver; compression ratios, PLE, and GQA head counts appear in
  hover tooltips.
- **Prefill sweep** — a wave climbs the stack at the measured prefill rate;
  the cached part of the context is skipped, so KV-cache reuse is visible.
- **Decode loop** — the autoregressive loop (output → back to input) pulses at
  the real tok/s (one orbit = 10 tokens).
- **Draft head** — MTP or an external draft model (e.g. Muse Glimmer's
  DFlash), flickering at the live speculative-decode acceptance rate.
- **Context-window bar** — the runtime context window as used vs. free, with
  the last turn's fresh-vs-cached split and per-turn growth ticks.
- **Vision encoder** — shown (statically, never faking motion) when the server
  was started with `--mmproj`.
- **Agent ribbon** — real `/pulse` stage events and recent generations as
  prefill▸decode bars, width proportional to time.

The view adapts to whatever the model file declares: dense models show no MoE
markers, models without a draft head show a plain output head, and sliding-
window patterns render per-layer. It has been validated against both
`qwen4exp` (Qwen4-35B-A3B) and `muse-glimmer` (Muse Glimmer 1.5 30B) metadata.

**Honesty note:** the skeleton is the model's real architecture and the motion
is driven by real measurements — but it is *not* a map of internal activations
or "thoughts", which cannot be observed from outside the server. The page says
so itself.

## HTTP API

The dashboard's own server (port 8000):

| Endpoint | Method | Purpose |
|---|---|---|
| `/stats` | GET | Latest sample + 10-min history + request log |
| `/mind` | GET | Fast (500 ms) snapshot: phase, live tok/s, cache/spec ratios, context window, events, requests |
| `/anatomy-data` | GET | Parsed GGUF metadata for the anatomy view (cached; 503 if the model can't be read) |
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