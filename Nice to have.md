# Nice to have

Feature ideas for GPUStats, ordered by value/effort. All ideas respect the
project constraints: plain HTML/JS/CSS + Python stdlib only, zero dependencies,
no Node, manual launch, bind 127.0.0.1 only, and the honesty rule (never
present simulated data as real; unknowns render as `—`).

**Status:** #2 (part 3a) and #3 are implemented. #1 (token microscope) was
built, then removed on request — the design notes under it are kept in case
it returns. #4–#7 remain ideas.

---

## 1. Token microscope — medium effort, high insight — ⛔ removed

**What:** Live token stream visualization — show the actual tokens being
generated as they arrive, with per-token timing, sampling entropy, and (if
available) top-k candidates.

**Why:** The anatomy flow shows *rates* (tok/s), but not *content*. This
closes the loop: "what is the model actually producing, and how confident
is it?"

**How:** llama-server exposes `/props` and slot state with `n_tokens`;
`/metrics` has timing. Token text requires either parsing the streaming
response (proven to work via the removed `/demo-stream` endpoint below) or
adding a WebSocket bridge. Start with timing + position; add text later if
the API allows it cleanly.

**Scope note:** Was deliberately skipped earlier — revisit only if the
streaming API gives clean per-token data without fragile parsing.

**Status (built, then removed):** This was implemented as a collapsible
panel on `/anatomy` — server endpoint `/demo-stream` ran a real streamed
generation with `logprobs: true, top_logprobs: 3`, rendering per-token
confidence, reasoning tokens, and latency. It was removed afterwards because
demos aren't wanted in the project currently. The notes above (SSE + logprobs
work on this llama-server build; `/slots` idle state exposes only counters,
no token text) remain valid if it is ever revisited.

---

## 2. Multi-model comparison — high effort, high value — ✅ 3a done

**What:** Side-by-side dashboard cards for 2–3 concurrent llama-server
instances (if Studio allows it, or extra instances started manually).

**Why:** The machine has 3 GPUs and ~95 GB RAM — small models can run in
parallel. Comparing "Qwen4-35B vs. Gemma-4-31B vs. NemoChonk-95B" on the
same prompt shows real differences in speed, memory split, and quality
(via the token stream).

**How:** Extend `_find_llama_server()` to return a list, not just the first
match. `/stats` payload gets `instances: [...]`. Frontend: tabbed or grid
layout, one card per instance. Anatomy view would need per-instance
metadata too (cache is already path-keyed, which helps).

**Status (3a done, 3b remains):** `_find_llama_servers()` (plural) discovers
every llama-server process; `/stats` now carries `instances: [...]` with
per-instance phase, live tok/s, and exact per-pid VRAM (single shared
nvidia-smi pass, cached at slow cadence). Frontend shows a "Model instances"
card grid that appears only when ≥2 servers run. Verified with a fake second
process (correctly shows `error` + no GPU context) and single-instance
regression. Still to do (**3b**): per-instance logs/charts and an anatomy
metadata selector, so each instance gets the full treatment rather than a
summary card.

---

## 3. Prompt-cache hit rate over time — low effort, diagnostic — ✅ done

**What:** A small chart (or stat) showing the *percentage* of prompts that
were fully/mostly cached across recent requests, not just the current one.

**Why:** `cached_ratio` already exists per request in the timeline.
Aggregating it over 10 minutes shows whether the typical usage pattern
(long context? short turns?) gets good KV-cache reuse, or whether it's
constantly re-prefilling.

**How:** Server already tracks `_slot_hist`; extend the history deque to
store `(timestamp, cached_ratio)` pairs. Frontend: reuse the canvas chart
code — add a third line or a small area chart below the tok/s chart.

**Status (done):** Built slightly differently than planned — as a discrete
dot per completed request (not an interpolated line), colored by reuse
share: green ≥80%, amber 40–80%, red <40%, over a 10-minute window.
Frontend-only (the request log already carries per-request cache stats), so
zero server changes. Discrete dots were chosen deliberately: nothing is
implied between requests.

---

## 4. GGUF metadata browser — low effort, nice-to-have

**What:** A `/models` page listing every GGUF in `~/.cache/huggingface/hub`,
showing parsed metadata (layers, experts, context, file size), with a click
through to a static "identity card" preview (same as `/anatomy` minus the
live flow).

**Why:** ~18 models are cached. Seeing specs at a glance (without loading
anything) helps pick what to run, and surfaces duplicates or near-misses.

**How:** Server: glob the cache, reuse `_parse_gguf_metadata`, return a
list (watch for the transient symlink `FileNotFoundError` race — retry
opens, same as the anatomy parser). Frontend: table or card grid, each row
`name · arch · layers · experts · size`, clickable → modal or detail page.

---

## 5. Alerts / thresholds — medium effort, operational

**What:** Optional notification (persistent banner first; email/desktop via
external tools behind a flag) when:

- GPU VRAM usage > 95% on any card (OOM risk)
- System RAM > 90% (model loading will fail or thrash)
- Inference rate drops below a threshold for >10 s (something's wrong)
- Disk free space < 10 GB (breaks KV-cache writes)

**Why:** Large models on a fixed hardware budget — early warnings prevent
crashes and lost generations.

**How:** Server: `_check_thresholds(sample)` after each `_collect_sample`,
push to an `_alerts` deque; surface in `/stats`. Frontend: banner or toast.
Email/desktop (`sendmail`, `notify-send`) stays optional behind a
`--alerts=email` flag so the zero-dependency default is untouched.

---

## 6. Export / snapshot — low effort, archival

**What:** A button ("Export snapshot") downloading the current `/stats` +
`/anatomy-data` + last 10 minutes of history as JSON (optionally a PNG of
the dashboard charts via `canvas.toDataURL()`).

**Why:** Debugging ("what was the state when generation was slow?"),
sharing results, archiving a session.

**How:** Server: `/export` endpoint returning a zip (`stats.json`,
`anatomy.json`, `history.json`) — `zipfile` is stdlib. Frontend: button →
`fetch('/export')` → download.

---

## 7. Cost / energy estimator — low effort, educational

**What:** Rolling "watt-hours used this session" (and optional estimated
cost at a user-entered $/kWh), integrated from the per-GPU power samples
already in the history.

**Why:** 3× 2080 Ti at 60–90 W under load is real money over long sessions;
seeing it makes the cost tangible.

**How:** Frontend: integrate GPU power over the history deque (sampled every
2 s). Display "Session energy: 45 Wh (≈ $0.01)" in the inference card or a
new stats row. No server change needed — data is already there.

---

## Recommended first picks

1. **Token microscope** — ⛔ built, then removed (demos not wanted
   currently); design notes kept under #1.
2. **Prompt-cache hit rate chart** — ✅ low effort, shows whether the usage
   pattern is efficient. Built (see #3).
3. **Multi-model comparison** — ✅ the hardware exists; side-by-side model
   comparison is genuinely useful. Built as 3a (live instance cards); 3b
   (per-instance logs/charts/anatomy) remains.

## Explicitly out of scope (decided earlier)

- **Expert-routing grid** — needs a llama.cpp patch (declined).
- **`general.file_type` enum mapping** — risky; quantization is shown via
  model-file basename + real file size instead.
- **Fake fallbacks of any kind** — the `|| 41` layer hack is gone for good;
  unknown facts render as `—`.