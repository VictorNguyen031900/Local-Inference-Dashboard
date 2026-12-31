"use strict";

const POLL_MS = 2000;

const statusEl = document.getElementById("status");
const gpuGrid = document.getElementById("gpus");
const cpuValueEl = document.getElementById("cpu-value");
const cpuBarEl = document.getElementById("cpu-bar");
const memValueEl = document.getElementById("mem-value");
const memBarEl = document.getElementById("mem-bar");
const memModelEl = document.getElementById("mem-model");
const cpuTempEl = document.getElementById("cpu-temp-value");
const storageDeviceEl = document.getElementById("storage-device");
const storageValueEl = document.getElementById("storage-value");
const storageBarEl = document.getElementById("storage-bar");
const storageFreeEl = document.getElementById("storage-free");
const storageReadEl = document.getElementById("storage-read");
const storageWriteEl = document.getElementById("storage-write");
const instancesCardEl = document.getElementById("instances-card");
const instancesCountEl = document.getElementById("instances-count");
const instancesGridEl = document.getElementById("instances-grid");
const inferModelEl = document.getElementById("infer-model");
const tokValueEl = document.getElementById("tok-value");
const inferStatusEl = document.getElementById("infer-status");
const inferPhaseEl = document.getElementById("infer-phase");
const prefillValueEl = document.getElementById("prefill-value");
const prefillSubEl = document.getElementById("prefill-sub");
const decodeSubEl = document.getElementById("decode-sub");
const genValueEl = document.getElementById("gen-value");
const genSubEl = document.getElementById("gen-sub");
const tpsChartEl = document.getElementById("tps-chart");
const gpuChartEl = document.getElementById("gpu-chart");
const cacheChartEl = document.getElementById("cache-chart");
const reqBodyEl = document.getElementById("req-body");
const reqEmptyEl = document.getElementById("req-empty");

const HISTORY_SECONDS = 600; // must match HISTORY_SECONDS in server.py
const CHART_HEIGHT = 110;
const PAD = { left: 40, right: 18, top: 8, bottom: 20 };
const GPU_LINE_COLORS = ["#58a6ff", "#d29922", "#bc8cff"];

let lastHistory = [];
let lastRequests = []; // completed requests, for the cache-reuse chart

let gpuCards = []; // [{ card, refs }, ...] built once per GPU set

function barColor(pct) {
  if (pct >= 85) return "red";
  if (pct >= 60) return "amber";
  return "green";
}

function setBar(barEl, pct) {
  const clamped = Math.max(0, Math.min(100, pct ?? 0));
  barEl.style.width = `${clamped}%`;
  barEl.className = `bar-fill ${barColor(clamped)}`;
}

function formatGb(mb) {
  return mb === null || mb === undefined ? "--" : (mb / 1024).toFixed(1);
}

function buildGpuCard(gpu) {
  const card = document.createElement("article");
  card.className = "card gpu-card";
  card.innerHTML = `
    <header class="card-header">
      <span class="gpu-index">GPU ${gpu.index}</span>
      <h2 class="gpu-name"></h2>
    </header>
    <div class="metric">
      <div class="metric-head">
        <span class="label">Load</span>
        <span class="value" data-ref="load"></span>
      </div>
      <div class="bar"><div class="bar-fill" data-ref="load-bar"></div></div>
    </div>
    <div class="metric">
      <div class="metric-head">
        <span class="label">VRAM</span>
        <span class="value" data-ref="vram"></span>
      </div>
      <div class="bar"><div class="bar-fill" data-ref="vram-bar"></div></div>
      <p class="gpu-model-mem" data-ref="model-mem"></p>
    </div>
    <footer class="gpu-footer">
      <div class="stat">
        <span class="label">Power</span>
        <span class="value" data-ref="power"></span>
      </div>
      <div class="stat">
        <span class="label">Temp</span>
        <span class="value" data-ref="temp"></span>
      </div>
    </footer>
  `;
  // Strip the vendor prefix so long names fit on one line.
  card.querySelector(".gpu-name").textContent =
    gpu.name.replace(/^NVIDIA GeForce\s+/i, "");

  const refs = {};
  card.querySelectorAll("[data-ref]").forEach((el) => {
    refs[el.dataset.ref] = el;
  });
  return { card, refs };
}

function renderGpus(gpus, modelMem) {
  // Rebuild the cards only when the GPU count changes.
  if (gpuCards.length !== gpus.length) {
    gpuGrid.textContent = "";
    gpuCards = gpus.map((gpu) => {
      const entry = buildGpuCard(gpu);
      gpuGrid.appendChild(entry.card);
      return entry;
    });
  }

  gpus.forEach((gpu, i) => {
    const { refs } = gpuCards[i];

    refs.load.textContent =
      gpu.load_pct === null ? "--" : `${gpu.load_pct.toFixed(0)}%`;
    setBar(refs["load-bar"], gpu.load_pct);

    const vramPct = gpu.mem_total_mb
      ? (gpu.mem_used_mb / gpu.mem_total_mb) * 100
      : 0;
    refs.vram.textContent =
      `${formatGb(gpu.mem_used_mb)} / ${formatGb(gpu.mem_total_mb)} GB`;
    setBar(refs["vram-bar"], vramPct);

    // Per-process VRAM attributed to the llama-server pid, when known.
    const modelMb =
      modelMem && modelMem.vram_mb ? modelMem.vram_mb[gpu.index] : undefined;
    refs["model-mem"].textContent =
      modelMb != null ? `of which model: ${formatGb(modelMb)} GB` : "";

    refs.power.textContent =
      gpu.power_draw_w === null ? "--" : `${gpu.power_draw_w.toFixed(1)} W`;
    refs.temp.textContent =
      gpu.temperature_c === null ? "--" : `${gpu.temperature_c.toFixed(0)} °C`;
  });
}

function fmtTokens(n) {
  if (n == null) return "--";
  if (n >= 100000) return `${Math.round(n / 1000)}k`;
  if (n >= 1000) return `${(n / 1000).toFixed(1)}k`;
  return String(n);
}

function renderInference(info, requests) {
  inferModelEl.textContent = info && info.model ? info.model : "";

  const open = requests ? requests.open : null;
  const completed = (requests && requests.completed) || [];
  const last = completed.length ? completed[completed.length - 1] : null;

  if (!info || !info.found || info.error) {
    for (const el of [prefillValueEl, tokValueEl, genValueEl]) {
      el.textContent = "--";
    }
    prefillSubEl.textContent = "";
    decodeSubEl.textContent = "";
    genSubEl.textContent = "";
    inferPhaseEl.textContent = info && info.found ? "error" : "offline";
    inferPhaseEl.className = "phase-pill";
    inferStatusEl.textContent =
      info && info.found
        ? `metrics error: ${info.error}`
        : "llama-server not running";
    inferStatusEl.className = "infer-status err";
    return;
  }

  const phase = info.phase || "idle";
  inferPhaseEl.textContent = phase;
  inferPhaseEl.className =
    "phase-pill" + (phase === "prefill" || phase === "decoding" ? ` ${phase}` : "");

  // Prefill: live rate while the prompt is being ingested, otherwise the
  // last completed request's exact prefill speed.
  if (phase === "prefill") {
    prefillValueEl.textContent =
      info.live_prefill_tps == null ? "…" : String(Math.round(info.live_prefill_tps));
    prefillSubEl.textContent =
      `${fmtTokens(open ? open.fresh_prompt : info.prompt_tokens)} fresh tokens` +
      (open && open.cached_ratio != null && open.cached_ratio > 0.01
        ? ` · ${Math.round(open.cached_ratio * 100)}% cached`
        : "");
  } else if (last && last.prefill_tps != null) {
    prefillValueEl.textContent = String(Math.round(last.prefill_tps));
    prefillSubEl.textContent =
      `${fmtTokens(last.prompt_tokens)} in ${last.prefill_secs}s` +
      (last.cached_ratio != null && last.cached_ratio > 0.01
        ? ` · ${Math.round(last.cached_ratio * 100)}% cached`
        : "");
  } else {
    prefillValueEl.textContent = "--";
    prefillSubEl.textContent = last ? "prompt fully cached" : "no request yet";
  }

  // Decode: live rate while generating, otherwise the held last rate.
  if (info.active && phase !== "prefill") {
    tokValueEl.textContent =
      info.live_tps == null ? "--" : info.live_tps.toFixed(1);
    decodeSubEl.textContent = "during generation";
  } else {
    const tps = info.last_tps > 0 ? info.last_tps : null;
    tokValueEl.textContent = tps == null ? "--" : tps.toFixed(1);
    decodeSubEl.textContent = tps == null ? "idle" : "last measured";
  }

  // Generation: end-to-end (all tokens / wall time), live while a request
  // is open, final for the last completed one.
  if (open) {
    const elapsed = Math.max(0.1, Date.now() / 1000 - open.start);
    const total = (open.fresh_prompt || 0) + (open.tokens || 0);
    genValueEl.textContent = String(Math.round(total / elapsed));
    genSubEl.textContent = `so far · ${fmtTokens(total)} tokens`;
  } else if (last && last.e2e_tps != null) {
    genValueEl.textContent = String(Math.round(last.e2e_tps));
    genSubEl.textContent = `${fmtTokens((last.prompt_tokens || 0) + last.tokens)} in ${last.duration}s`;
  } else {
    genValueEl.textContent = "--";
    genSubEl.textContent = "end-to-end, last request";
  }

  inferStatusEl.textContent =
    phase === "prefill"
      ? "prefilling prompt…"
      : phase === "decoding"
        ? "generating…"
        : "idle";
  inferStatusEl.className = "infer-status" + (phase === "idle" ? "" : " active");
}

// --- Activity charts ---------------------------------------------------------

function prepCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || 300;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(CHART_HEIGHT * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, CHART_HEIGHT);
  return { ctx, w };
}

function drawFrame(ctx, w, yMax, yTicks) {
  const left = PAD.left;
  const right = w - PAD.right;
  const top = PAD.top;
  const bottom = CHART_HEIGHT - PAD.bottom;
  const now = Date.now() / 1000;

  ctx.lineWidth = 1;
  ctx.font = "10px system-ui, sans-serif";

  // Horizontal gridlines with y-axis labels.
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const v of yTicks) {
    const y = bottom - (v / yMax) * (bottom - top);
    ctx.strokeStyle = "#232a35";
    ctx.beginPath();
    ctx.moveTo(left, y);
    ctx.lineTo(right, y);
    ctx.stroke();
    ctx.fillStyle = "#939cab";
    ctx.fillText(String(Math.round(v)), left - 6, y);
  }

  // Relative-time x labels, shared by both charts.
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (let m = HISTORY_SECONDS / 60; m >= 0; m -= 2) {
    const x = left + ((HISTORY_SECONDS - m * 60) / HISTORY_SECONDS) * (right - left);
    ctx.fillStyle = "#939cab";
    ctx.fillText(m === 0 ? "now" : `-${m}m`, x, bottom + 5);
  }
  return { left, right, top, bottom, now };
}

function timeToX(t, b) {
  return b.left + ((t - (b.now - HISTORY_SECONDS)) / HISTORY_SECONDS) * (b.right - b.left);
}

function drawTpsChart(history) {
  const { ctx, w } = prepCanvas(tpsChartEl);

  let maxTps = 0;
  for (const s of history) maxTps = Math.max(maxTps, s.tps || 0);
  const yMax = Math.max(50, Math.ceil((maxTps * 1.1) / 50) * 50);
  const b = drawFrame(ctx, w, yMax, [0, yMax / 2, yMax]);

  // Idle samples plot on the zero baseline, so gaps read as "not generating".
  const pts = [];
  for (const s of history) {
    if (s.t < b.now - HISTORY_SECONDS) continue;
    pts.push({
      x: timeToX(s.t, b),
      y: b.bottom - ((s.tps || 0) / yMax) * (b.bottom - b.top),
    });
  }
  if (pts.length < 2) return;

  ctx.beginPath();
  ctx.moveTo(pts[0].x, b.bottom);
  for (const p of pts) ctx.lineTo(p.x, p.y);
  ctx.lineTo(pts[pts.length - 1].x, b.bottom);
  ctx.closePath();
  ctx.fillStyle = "rgba(63, 185, 80, 0.18)";
  ctx.fill();

  ctx.beginPath();
  pts.forEach((p, i) => (i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
  ctx.strokeStyle = "#3fb950";
  ctx.lineWidth = 1.5;
  ctx.stroke();
}

function drawGpuChart(history) {
  const { ctx, w } = prepCanvas(gpuChartEl);
  const b = drawFrame(ctx, w, 100, [0, 50, 100]);

  const gpuCount = history.reduce((n, s) => Math.max(n, s.g ? s.g.length : 0), 0);
  for (let gi = 0; gi < gpuCount; gi++) {
    ctx.beginPath();
    let started = false;
    for (const s of history) {
      if (s.t < b.now - HISTORY_SECONDS) continue;
      const v = s.g ? s.g[gi] : null;
      if (v === null || v === undefined) {
        started = false; // missing data — break the line
        continue;
      }
      const x = timeToX(s.t, b);
      const y = b.bottom - (v / 100) * (b.bottom - b.top);
      if (!started) {
        ctx.moveTo(x, y);
        started = true;
      } else {
        ctx.lineTo(x, y);
      }
    }
    ctx.strokeStyle = GPU_LINE_COLORS[gi % GPU_LINE_COLORS.length];
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }
}

function drawCacheChart(requests) {
  const { ctx, w } = prepCanvas(cacheChartEl);
  const b = drawFrame(ctx, w, 100, [0, 50, 100]);

  // One dot per completed generation that reports a cache ratio. These are
  // discrete, exactly-measured events — not a continuous signal — so they
  // are plotted as dots, never interpolated into a line. Requests with no
  // ratio (no prompt) are skipped rather than drawn as 0.
  for (const r of requests) {
    if (r.cached_ratio == null) continue;
    if (r.start < b.now - HISTORY_SECONDS) continue;
    const pct = r.cached_ratio * 100;
    const x = timeToX(r.start, b);
    const y = b.bottom - (pct / 100) * (b.bottom - b.top);
    ctx.beginPath();
    ctx.arc(x, y, 3, 0, Math.PI * 2);
    ctx.fillStyle = pct >= 80 ? "#3fb950" : pct >= 40 ? "#d8a02a" : "#f0564d";
    ctx.globalAlpha = 0.85;
    ctx.fill();
    ctx.globalAlpha = 1;
  }
}

function drawCharts() {
  drawTpsChart(lastHistory);
  drawGpuChart(lastHistory);
  drawCacheChart(lastRequests);
}

// --- Request log --------------------------------------------------------------

function formatTime(epochSeconds) {
  return new Date(epochSeconds * 1000).toLocaleTimeString();
}

function renderRequests(requests) {
  reqBodyEl.textContent = "";

  const open = requests ? requests.open : null;
  if (open) {
    const row = document.createElement("tr");
    row.className = "live";
    const elapsed = Math.max(0, Date.now() / 1000 - open.start);
    row.innerHTML =
      `<td>${formatTime(open.start)}</td>` +
      `<td>${elapsed.toFixed(0)}s</td>` +
      `<td>${fmtTokens(open.fresh_prompt)}</td>` +
      `<td>--</td>` +
      `<td>${open.tokens || "--"}</td>` +
      `<td>${open.tps == null ? "--" : open.tps.toFixed(1)}</td>`;
    reqBodyEl.appendChild(row);
  }

  const completed = (requests && requests.completed) || [];
  for (let i = completed.length - 1; i >= 0; i--) {
    const r = completed[i];
    const row = document.createElement("tr");
    row.innerHTML =
      `<td>${formatTime(r.start)}</td>` +
      `<td>${r.duration.toFixed(1)}s</td>` +
      `<td>${fmtTokens(r.prompt_tokens)}</td>` +
      `<td>${r.prefill_tps == null ? "--" : Math.round(r.prefill_tps)}</td>` +
      `<td>${r.tokens}</td>` +
      `<td>${r.avg_tps.toFixed(1)}</td>`;
    reqBodyEl.appendChild(row);
  }

  reqEmptyEl.style.display = reqBodyEl.children.length ? "none" : "";
}

// --- Model instances (multi-server comparison) --------------------------------
//
// Hidden unless more than one llama-server is running. Each card shows the
// model, its live phase, decode speed, and its exact VRAM footprint (from
// nvidia-smi per-process accounting), so side-by-side models can be compared.

function renderInstances(inference) {
  const instances = (inference && inference.instances) || [];
  if (instances.length < 2) {
    instancesCardEl.hidden = true;
    return;
  }
  instancesCardEl.hidden = false;
  instancesCountEl.textContent = `${instances.length} running`;
  instancesGridEl.textContent = "";

  for (const inst of instances) {
    const phase = inst.phase || "unknown";
    const phaseClass =
      phase === "prefill" || phase === "decoding" ? ` ${phase}` : "";
    const tps = inst.tps != null ? `${inst.tps.toFixed(1)} tok/s` : "--";
    const vram =
      inst.vram_total_mb != null
        ? `${formatGb(inst.vram_total_mb)} GB VRAM`
        : "no GPU context";

    const card = document.createElement("div");
    card.className = "instance-card" + (inst.primary ? " primary" : "");

    const name = document.createElement("div");
    name.className = "instance-model";
    name.textContent = inst.model || "unknown";
    name.title = inst.model || "";

    const meta = document.createElement("div");
    meta.className = "instance-meta";
    const pill = document.createElement("span");
    pill.className = "phase-pill" + phaseClass;
    pill.textContent = phase;
    const speed = document.createElement("span");
    speed.className = "instance-tps";
    speed.textContent = tps;
    meta.appendChild(pill);
    meta.appendChild(speed);

    const foot = document.createElement("div");
    foot.className = "instance-vram";
    foot.textContent = vram;

    card.appendChild(name);
    card.appendChild(meta);
    card.appendChild(foot);
    instancesGridEl.appendChild(card);
  }
}

function render(data) {
  if (data.ready === false) {
    setStatus("waiting for first sample…", false);
    return;
  }
  renderGpus(data.gpus, data.memory && data.memory.model);
  renderInference(data.inference, data.requests);
  renderInstances(data.inference);

  lastHistory = data.history || [];
  lastRequests = (data.requests && data.requests.completed) || [];
  renderRequests(data.requests);
  drawCharts();

  const cpu = data.cpu_load_pct;
  cpuValueEl.textContent = cpu === null ? "--" : `${cpu.toFixed(1)}%`;
  setBar(cpuBarEl, cpu);

  const cpuTemp = data.cpu_temp_c;
  cpuTempEl.textContent = cpuTemp == null ? "--" : `${cpuTemp.toFixed(1)} °C`;

  const st = data.storage;
  if (st) {
    const totalMb = st.total_bytes / 1048576;
    const usedMb = st.used_bytes / 1048576;
    storageDeviceEl.textContent = st.device || "";
    storageValueEl.textContent =
      `${formatGb(usedMb)} / ${formatGb(totalMb)} GB`;
    setBar(storageBarEl, totalMb ? (usedMb / totalMb) * 100 : 0);
    storageFreeEl.textContent =
      `${formatGb(st.free_bytes / 1048576)} GB free on ${st.mount || "?"}`;
    storageReadEl.textContent =
      st.read_mbps == null ? "--" : `${st.read_mbps.toFixed(1)} MB/s`;
    storageWriteEl.textContent =
      st.write_mbps == null ? "--" : `${st.write_mbps.toFixed(1)} MB/s`;
  }

  const mem = data.memory;
  memValueEl.textContent =
    `${formatGb(mem.used_mb)} / ${formatGb(mem.total_mb)} GB`;
  setBar(
    memBarEl,
    mem.total_mb ? (mem.used_mb / mem.total_mb) * 100 : 0
  );

  // Model's share of system RAM: the llama-server process's resident set.
  const model = mem.model;
  memModelEl.textContent =
    model && model.rss_mb != null
      ? `of which llama-server: ${formatGb(model.rss_mb)} GB`
      : model
        ? "of which llama-server: --"
        : "";
  memModelEl.title = model
    ? "Resident memory (RSS) of the llama-server process. With an mmap'd model file this includes file-backed pages — an upper bound on its private RAM."
    : "";
}

function setStatus(text, isError) {
  statusEl.textContent = text;
  statusEl.className = `status ${isError ? "status-err" : ""}`;
}

async function poll() {
  try {
    const response = await fetch("/stats", { cache: "no-store" });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const data = await response.json();
    render(data);
    if (data.gpu_error) {
      setStatus(`GPU stats unavailable: ${data.gpu_error}`, true);
    } else {
      setStatus(`updated ${new Date().toLocaleTimeString()}`, false);
    }
  } catch {
    setStatus("server unreachable — retrying…", true);
  }
}

window.addEventListener("resize", () => {
  if (lastHistory.length) drawCharts();
});

poll();
setInterval(poll, POLL_MS);
