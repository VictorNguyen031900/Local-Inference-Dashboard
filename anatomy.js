"use strict";

// Live anatomy view, two registers:
//
// 1. IDENTITY CARD (left) — static facts parsed from the model's GGUF
//    metadata. Unknown facts render as "—"; nothing is invented.
// 2. FLOW PIPELINE (center) — the inference pipeline as it actually runs:
//    context window → ingestion (prefill) → model (black box: internals are
//    not observable) → production (decode) → autoregressive loop. Every
//    motion is driven by measured signals from llama-server, and the flow
//    renders identically for ANY model — MoE or dense, any architecture —
//    because it makes no structural assumptions.

const canvas = document.getElementById("flow-canvas");
const ctx = canvas.getContext("2d");
const phaseBadge = document.getElementById("phase-badge");

const C = {
  cached: "#58a6ff",
  fresh: "#3fb950",
  decode: "#3fb950",
  prefill: "#58a6ff",
  dim: "#939cab",
  track: "rgba(35, 42, 53, 0.45)",
  boxFill: "#141922",
  boxBorder: "#232a35",
};

let W = 0;
let H = 0;
let meta = null; // parsed GGUF metadata (null = unavailable)
let mind = null; // latest /mind payload
let lastModelPath = null; // for model-switch detection
let lastFrame = performance.now();
let anim = { prefill: 0, decode: 0 }; // smoothed phase levels
let loopPhase = 0; // orbit parameter: 1 revolution = 10 tokens
let pIn = []; // ingestion particles
let pOut = []; // production particles
let spawnIn = 0;
let spawnOut = 0;

// --- data loading -------------------------------------------------------------

async function loadAnatomy() {
  let data = null;
  try {
    const res = await fetch("/anatomy-data", { cache: "no-store" });
    if (res.ok) data = await res.json();
  } catch {
    /* transient: retry on next poll */
  }
  // On failure, drop stale metadata — showing the PREVIOUS model's facts
  // after a switch would be exactly the bug this view exists to avoid.
  meta = data;
  updateCard();
}

async function pollMind() {
  try {
    const res = await fetch("/mind", { cache: "no-store" });
    if (!res.ok) return;
    mind = await res.json();
    if (mind.model_path !== lastModelPath) {
      lastModelPath = mind.model_path;
      loadAnatomy(); // model switched underneath us
    }
    updateCard(); // name fallback uses mind.model_path
    updateSignals();
    updateChips();
    updateTimeline();
  } catch {
    /* keep last snapshot */
  }
}

// --- identity card ----------------------------------------------------------------

function fmtK(n) {
  if (n == null) return "–";
  if (n >= 100000) return `${Math.round(n / 1000)}k`;
  if (n >= 1000) return `${(n / 1000).toFixed(1)}k`;
  return String(n);
}

function fmtBytes(b) {
  if (b == null) return "?";
  if (b >= 1e9) return `${(b / 1e9).toFixed(1)} GB`;
  if (b >= 1e6) return `${(b / 1e6).toFixed(0)} MB`;
  return `${b} B`;
}

function setD(id, text, title) {
  const el = document.getElementById(id);
  if (!el) return;
  el.textContent = text;
  if (title !== undefined) el.title = title;
}

function updateCard() {
  const FACT_IDS = [
    "f-layers", "f-experts", "f-attention", "f-context",
    "f-file", "f-draft", "f-vision",
  ];

  if (!meta) {
    let name = "waiting for model…";
    if (mind && mind.model_path) name = mind.model_path.split("/").pop();
    setD("card-name", name);
    setD("card-arch", mind ? "metadata unavailable — flow below still live" : "\u00a0");
    for (const id of FACT_IDS) setD(id, "—", undefined);
    setD("model-label", "");
    return;
  }

  const m = meta.meta;
  const p = `${meta.arch}.`;
  const n = m[p + "block_count"];

  setD("card-name", m["general.name"] || meta.model || "unknown model");
  setD("card-arch", [meta.arch, m["general.size_label"]].filter(Boolean).join(" · "));

  setD("f-layers", n != null ? String(n) : "—");

  const experts = m[p + "expert_count"];
  if (experts) {
    setD("f-experts", `${experts} → ${m[p + "expert_used_count"] || "?"} / token (MoE)`);
  } else {
    setD("f-experts", n != null ? "dense (no MoE)" : "—");
  }

  // attention: describe whatever the metadata declares
  const heads = m[p + "attention.head_count"];
  const kv = m[p + "attention.head_count_kv"];
  const rec = m[p + "attention.recurrent_layers"];
  const slap = m[p + "attention.sliding_window_pattern"];
  const swin = m[p + "attention.sliding_window"];
  const a = [];
  if (Array.isArray(rec)) {
    a.push(`${rec.filter(Boolean).length} recurrent + ${rec.filter((x) => !x).length} full`);
  } else if (Array.isArray(slap)) {
    a.push(
      `sliding ${swin ? fmtK(swin) : ""} ×${slap.filter(Boolean).length}` +
        ` + full ×${slap.filter((x) => !x).length}`
    );
  } else if (n) {
    a.push(`uniform ×${n}`);
  }
  // head counts can be scalars or per-layer arrays — summarize, never dump
  const fmtHeads = (v) =>
    Array.isArray(v)
      ? [...new Set(v)].sort((x, y) => x - y).join("/")
      : v != null
        ? String(v)
        : "?";
  if (heads) a.push(`${fmtHeads(heads)} Q / ${fmtHeads(kv)} KV`);
  const idx = m[p + "attention.indexer.top_k"];
  if (idx) a.push(`indexer top-${idx}`);
  setD("f-attention", a.length ? a.join(" · ") : "—");

  const ctxMax = m[p + "context_length"] || m["general.context_length"];
  setD("f-context", ctxMax ? `${fmtK(ctxMax)} max` : "—");

  if (meta.file && meta.file.name) {
    setD("f-file", `${meta.file.name} · ${fmtBytes(meta.file.bytes)}`, meta.file.name);
  } else {
    setD("f-file", "—");
  }

  if (meta.draft) {
    setD("f-draft", `${meta.draft.arch} · ${meta.draft.layers || "?"} layers`);
  } else if (m[p + "nextn_predict_layers"]) {
    setD("f-draft", `built-in MTP ×${m[p + "nextn_predict_layers"]}`);
  } else {
    setD("f-draft", "none");
  }

  setD("f-vision", meta.vision ? "yes (mmproj)" : "no");

  const bits = [meta.model, meta.arch];
  if (n != null) bits.push(`${n} layers`);
  setD("model-label", bits.filter(Boolean).join(" · "));
}

// --- flow geometry -----------------------------------------------------------------

function resize() {
  const dpr = window.devicePixelRatio || 1;
  W = canvas.clientWidth || 300;
  H = canvas.clientHeight || 300;
  canvas.width = Math.round(W * dpr);
  canvas.height = Math.round(H * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}

function flowGeom() {
  const boxW = Math.max(130, Math.min(220, W * 0.22));
  const boxH = 100;
  const boxX = W * 0.5 - boxW / 2;
  const boxY = H * 0.4 - boxH / 2;
  const barX = 34;
  const barW = Math.max(60, boxX - 84 - barX);
  const barY = H * 0.4 - 10;
  const barH = 20;
  const loopY = Math.min(H - 46, H * 0.74);
  return { boxW, boxH, boxX, boxY, barX, barW, barY, barH, loopY };
}

function bez(p0, p1, p2, p3, t) {
  const it = 1 - t;
  return {
    x: it * it * it * p0.x + 3 * it * it * t * p1.x + 3 * it * t * t * p2.x + t * t * t * p3.x,
    y: it * it * it * p0.y + 3 * it * it * t * p1.y + 3 * it * t * t * p2.y + t * t * t * p3.y,
  };
}

// --- flow rendering ------------------------------------------------------------------

function drawFlow(now, dt) {
  ctx.clearRect(0, 0, W, H);
  const G = flowGeom();
  const phase = mind ? mind.phase : "unknown";
  const tps = mind && mind.tps != null ? mind.tps : 0;
  const prefillTps = mind && mind.prefill_tps != null ? mind.prefill_tps : 0;
  const open = mind && mind.requests ? mind.requests.open : null;
  const completed = (mind && mind.requests && mind.requests.completed) || [];
  const last = completed.length ? completed[completed.length - 1] : null;

  anim.prefill += ((phase === "prefill" ? 1 : 0) - anim.prefill) * Math.min(1, dt * 5);
  anim.decode += ((phase === "decoding" ? 1 : 0) - anim.decode) * Math.min(1, dt * 5);

  const phaseColor =
    phase === "prefill" ? C.prefill : phase === "decoding" ? C.decode : C.dim;

  // --- context window bar (input side) ---
  const windowTok =
    (mind && mind.context_window) ||
    (meta ? meta.meta[`${meta.arch}.context_length`] || meta.meta["general.context_length"] : 0) ||
    0;
  const rec = open || last;
  let total = rec ? rec.context_tokens : null;
  if (total == null) {
    // Fully-cached requests can lack a context total; walk back to the
    // last known one (the resident window only grows between turns).
    for (let i = completed.length - 1; i >= 0; i--) {
      if (completed[i].context_tokens) {
        total = completed[i].context_tokens;
        break;
      }
    }
  }
  const fresh = open ? open.fresh_prompt || 0 : last ? last.prompt_tokens || 0 : 0;
  const cached = total != null ? Math.max(0, total - fresh) : 0;

  ctx.font = "10px system-ui, sans-serif";
  ctx.textAlign = "left";
  ctx.globalAlpha = 0.85;
  ctx.fillStyle = C.dim;
  fitText("context window (tokens resident)", G.barX, G.barY - 10, G.boxX - 10);

  // track
  ctx.globalAlpha = 1;
  ctx.fillStyle = C.track;
  ctx.beginPath();
  ctx.roundRect(G.barX, G.barY, G.barW, G.barH, 4);
  ctx.fill();
  ctx.strokeStyle = C.boxBorder;
  ctx.lineWidth = 1;
  ctx.stroke();

  if (total && windowTok) {
    const cachedPx = Math.min(G.barW, (cached / windowTok) * G.barW);
    const freshPx = Math.min(G.barW - cachedPx, (fresh / windowTok) * G.barW);
    ctx.fillStyle = C.cached;
    ctx.globalAlpha = 0.75;
    ctx.beginPath();
    ctx.roundRect(G.barX, G.barY, Math.max(1, cachedPx), G.barH, [4, 0, 0, 4]);
    ctx.fill();
    ctx.fillStyle = C.fresh;
    ctx.globalAlpha = 0.85;
    ctx.beginPath();
    ctx.roundRect(G.barX + cachedPx, G.barY, Math.max(1, freshPx), G.barH, [0, 4, 4, 0]);
    ctx.fill();
    // growth ticks from recent requests
    ctx.globalAlpha = 0.6;
    ctx.fillStyle = "#d29922";
    for (const r of completed.slice(-8)) {
      if (!r.context_tokens) continue;
      const tx = G.barX + Math.min(1, r.context_tokens / windowTok) * G.barW;
      ctx.fillRect(tx, G.barY - 3, 1, 3);
    }
    ctx.globalAlpha = 0.9;
    ctx.fillStyle = C.dim;
    ctx.textAlign = "left";
    fitText(
      `${fmtK(total)} / ${fmtK(windowTok)} resident`,
      G.barX, G.barY + G.barH + 16, G.boxX - 10
    );
    ctx.globalAlpha = 0.55;
    fitText(
      "blue = KV-cached (skipped) · green = fresh",
      G.barX, G.barY + G.barH + 30, G.boxX - 10
    );
  } else {
    ctx.globalAlpha = 0.6;
    ctx.fillStyle = C.dim;
    ctx.textAlign = "left";
    fitText("no request seen yet", G.barX, G.barY + G.barH + 16, G.boxX - 10);
  }

  // --- autoregressive loop (output → input), universal to generation ---
  const p0 = { x: G.boxX + G.boxW * 0.78, y: G.boxY + G.boxH };
  const p3 = { x: G.barX + G.barW * 0.5, y: G.barY + G.barH + 10 };
  const p1 = { x: p0.x, y: G.loopY };
  const p2 = { x: p3.x, y: G.loopY };
  ctx.strokeStyle = C.decode;
  ctx.globalAlpha = 0.14 + 0.3 * anim.decode;
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.moveTo(p0.x, p0.y);
  ctx.bezierCurveTo(p1.x, p1.y, p2.x, p2.y, p3.x, p3.y);
  ctx.stroke();
  // arrowhead at the input end
  ctx.globalAlpha = 0.3 + 0.4 * anim.decode;
  ctx.fillStyle = C.decode;
  ctx.beginPath();
  ctx.moveTo(p3.x, p3.y - 2);
  ctx.lineTo(p3.x - 4, p3.y + 6);
  ctx.lineTo(p3.x + 4, p3.y + 6);
  ctx.closePath();
  ctx.fill();
  ctx.globalAlpha = 0.6;
  ctx.fillStyle = C.dim;
  ctx.textAlign = "center";
  ctx.fillText(
    "autoregressive loop · 1 orbit = 10 tokens",
    (p0.x + p3.x) / 2, G.loopY - 8
  );

  // orbiting particles while decoding
  if (anim.decode > 0.05 && tps > 0) {
    loopPhase += dt * (tps / 10);
    for (const off of [0, 0.33, 0.66]) {
      const t = (loopPhase + off) % 1;
      const q = bez(p0, p1, p2, p3, t);
      ctx.globalAlpha = Math.min(1, anim.decode) * 0.9;
      ctx.fillStyle = C.decode;
      ctx.beginPath();
      ctx.arc(q.x, q.y, 2.5, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // --- ingestion particles (prefill: fresh tokens → model) ---
  const inRate = phase === "prefill" && fresh > 0 ? Math.min(40, prefillTps / 8) : 0;
  spawnIn += inRate * dt;
  while (spawnIn >= 1 && pIn.length < 240) {
    spawnIn -= 1;
    const cachedPx = total && windowTok ? Math.min(G.barW, (cached / windowTok) * G.barW) : 0;
    const freshPx = total && windowTok ? Math.min(G.barW - cachedPx, (fresh / windowTok) * G.barW) : 0;
    const sx = G.barX + cachedPx + Math.random() * Math.max(2, freshPx);
    pIn.push({
      t: 0,
      x0: sx,
      y0: G.barY + G.barH / 2 + (Math.random() - 0.5) * 8,
      x1: G.boxX - 4,
      y1: G.boxY + G.boxH / 2 + (Math.random() - 0.5) * (G.boxH * 0.5),
    });
  }
  if (spawnIn >= 1) spawnIn = 0;
  for (const q of pIn) q.t += dt / 0.8;
  pIn = pIn.filter((q) => q.t <= 1);
  for (const q of pIn) {
    const x = q.x0 + (q.x1 - q.x0) * q.t;
    const y = q.y0 + (q.y1 - q.y0) * q.t;
    ctx.globalAlpha = 0.9 * (1 - q.t * 0.5);
    ctx.fillStyle = C.fresh;
    ctx.fillRect(x - 1.5, y - 1.5, 3, 3);
  }

  // --- production particles (decode: model → counter) ---
  const outX = G.boxX + G.boxW + 46;
  const outRate = phase === "decoding" ? Math.min(40, tps / 8) : 0;
  spawnOut += outRate * dt;
  while (spawnOut >= 1 && pOut.length < 240) {
    spawnOut -= 1;
    pOut.push({
      t: 0,
      x0: G.boxX + G.boxW + 2,
      y0: G.boxY + G.boxH / 2 + (Math.random() - 0.5) * (G.boxH * 0.5),
      x1: outX + 30,
      y1: G.boxY + G.boxH / 2 + (Math.random() - 0.5) * 40,
    });
  }
  if (spawnOut >= 1) spawnOut = 0;
  for (const q of pOut) q.t += dt / 0.9;
  pOut = pOut.filter((q) => q.t <= 1);
  for (const q of pOut) {
    const x = q.x0 + (q.x1 - q.x0) * q.t;
    const y = q.y0 + (q.y1 - q.y0) * q.t;
    ctx.globalAlpha = 0.9 * (1 - q.t * 0.6);
    ctx.fillStyle = C.decode;
    ctx.fillRect(x - 1.5, y - 1.5, 3, 3);
  }

  // --- model box (black box: internals are not observable) ---
  const activeLevel = Math.max(anim.prefill, anim.decode);
  const pulse = activeLevel > 0.05 ? 0.5 + 0.5 * Math.sin(now * 3.2) : 0;
  ctx.globalAlpha = 1;
  ctx.fillStyle = C.boxFill;
  ctx.strokeStyle = phaseColor;
  ctx.lineWidth = 1.5;
  ctx.shadowBlur = 14 * activeLevel * (0.4 + 0.6 * pulse);
  ctx.shadowColor = phaseColor;
  ctx.beginPath();
  ctx.roundRect(G.boxX, G.boxY, G.boxW, G.boxH, 10);
  ctx.fill();
  ctx.stroke();
  ctx.shadowBlur = 0;

  ctx.textAlign = "center";
  const cx = G.boxX + G.boxW / 2;
  ctx.globalAlpha = 0.75;
  ctx.fillStyle = C.dim;
  ctx.font = "10px system-ui, sans-serif";
  const boxName = (meta && (meta.meta["general.name"] || meta.model)) || "model";
  ctx.fillText(clip(boxName, 20), cx, G.boxY + 20);
  ctx.globalAlpha = 0.5;
  ctx.fillText(meta ? meta.arch : "metadata unavailable", cx, G.boxY + 34);

  const word =
    phase === "prefill" ? "ingesting" :
    phase === "decoding" ? "producing" :
    phase === "idle" ? "idle" : "connecting…";
  ctx.globalAlpha = 0.95;
  ctx.fillStyle = phaseColor;
  ctx.font = "600 14px system-ui, sans-serif";
  ctx.fillText(word, cx, G.boxY + 58);

  if (phase === "prefill" && prefillTps > 0) {
    ctx.globalAlpha = 0.8;
    ctx.fillStyle = C.dim;
    ctx.font = "10px system-ui, sans-serif";
    ctx.fillText(`${Math.round(prefillTps)} tok/s in`, cx, G.boxY + 76);
  } else if (phase === "decoding" && tps > 0) {
    ctx.globalAlpha = 0.8;
    ctx.fillStyle = C.dim;
    ctx.font = "10px system-ui, sans-serif";
    ctx.fillText(`${tps.toFixed(1)} tok/s out`, cx, G.boxY + 76);
  }

  // --- output counter ---
  const countRec = open || last;
  ctx.textAlign = "left";
  if (countRec && countRec.tokens != null) {
    ctx.globalAlpha = open ? 1 : 0.55;
    ctx.fillStyle = open ? C.decode : C.dim;
    ctx.font = "600 20px system-ui, sans-serif";
    ctx.fillText(fmtK(countRec.tokens), outX, G.boxY + G.boxH / 2 - 2);
    ctx.globalAlpha = 0.7;
    ctx.fillStyle = C.dim;
    ctx.font = "10px system-ui, sans-serif";
    ctx.fillText(open ? "tokens (live)" : "tokens (last)", outX, G.boxY + G.boxH / 2 + 14);
  } else {
    ctx.globalAlpha = 0.5;
    ctx.fillStyle = C.dim;
    ctx.font = "10px system-ui, sans-serif";
    ctx.fillText("output tokens", outX, G.boxY + G.boxH / 2);
  }

  // --- no-server state ---
  if (!mind) {
    ctx.globalAlpha = 0.7;
    ctx.fillStyle = C.dim;
    ctx.font = "11px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("waiting for llama-server…", W / 2, H - 18);
  }

  ctx.globalAlpha = 1;
}

function clip(s, max) {
  if (!s) return "";
  return s.length > max ? s.slice(0, max - 1) + "…" : s;
}

// Draw text, truncating with "…" so it never runs past maxX (the model box
// is drawn on top and would otherwise cover overflowing labels).
function fitText(text, x, y, maxX) {
  const w = maxX - x;
  if (w <= 12) return;
  if (ctx.measureText(text).width <= w) {
    ctx.fillText(text, x, y);
    return;
  }
  let s = text;
  while (s.length > 1 && ctx.measureText(s + "…").width > w) s = s.slice(0, -1);
  ctx.fillText(s + "…", x, y);
}

// --- rail: signals -------------------------------------------------------------------

function updateSignals() {
  const m = mind;
  if (!m) return;
  phaseBadge.textContent = m.phase;
  phaseBadge.className =
    "phase-badge" +
    (m.phase === "decoding" ? " decoding" : m.phase === "prefill" ? " prefill" : "");

  const open = m.requests ? m.requests.open : null;
  const completed = (m.requests && m.requests.completed) || [];
  const last = completed.length ? completed[completed.length - 1] : null;

  const prefillLive = m.prefill_tps;
  setD(
    "sg-prefill",
    m.phase === "prefill"
      ? prefillLive != null
        ? `${Math.round(prefillLive)} tok/s (live)`
        : "measuring…"
      : last && last.prefill_tps != null
        ? `${Math.round(last.prefill_tps)} tok/s (last)`
        : "–"
  );
  setD(
    "sg-decode",
    m.active && m.phase !== "prefill"
      ? m.tps != null
        ? `${m.tps.toFixed(1)} tok/s (live)`
        : "–"
      : last && last.avg_tps != null
        ? `${last.avg_tps.toFixed(1)} tok/s (last)`
        : "–"
  );
  setD("sg-e2e", last && last.e2e_tps != null ? `${Math.round(last.e2e_tps)} tok/s` : "–");
  const cr = open && open.cached_ratio != null ? open.cached_ratio : last ? last.cached_ratio : null;
  setD("sg-cache", cr != null ? `${Math.round(cr * 100)}%` : "–");
  setD("sg-spec", m.spec_accept != null ? `${Math.round(m.spec_accept * 100)}%` : "–");
  setD(
    "sg-gpu",
    m.gpu_load && m.gpu_load.length
      ? m.gpu_load.map((g) => (g == null ? "–" : `${Math.round(g)}%`)).join(" · ")
      : "–"
  );
}

// --- ribbon: agent events + request timeline ------------------------------------------

function updateChips() {
  const m = mind;
  if (!m) return;
  const chipsEl = document.getElementById("event-chips");
  const events = (m.events || []).slice(-12).reverse();
  chipsEl.textContent = "";
  if (!events.length) {
    chipsEl.innerHTML = '<span class="chips-empty">none yet</span>';
  }
  for (const e of events) {
    const chip = document.createElement("span");
    chip.className = `chip ${e.stage}`;
    chip.textContent = e.detail ? `${e.stage}: ${e.detail}` : e.stage;
    chip.title = new Date(e.t * 1000).toLocaleTimeString();
    chipsEl.appendChild(chip);
  }
}

function updateTimeline() {
  const m = mind;
  if (!m) return;
  const tlEl = document.getElementById("req-timeline");
  const completed = ((m.requests && m.requests.completed) || []).slice(-8).reverse();
  tlEl.textContent = "";
  if (!completed.length) {
    tlEl.innerHTML = '<span class="chips-empty">none yet</span>';
    return;
  }
  const maxDur = Math.max(...completed.map((r) => r.duration), 0.1);
  for (const r of completed) {
    const row = document.createElement("div");
    row.className = "tl-row";
    const prefillSecs = r.prefill_secs || 0;
    const decodeSecs = Math.max(0.05, r.duration - prefillSecs);
    const scale = 240 / maxDur; // px per second
    const prefillPx = Math.max(1, prefillSecs * scale);
    const decodePx = decodeSecs * scale;
    row.innerHTML =
      `<span style="width:64px">${new Date(r.start * 1000).toLocaleTimeString()}</span>` +
      `<span class="tl-bar" style="width:${prefillPx + decodePx}px" ` +
      `title="${r.tokens} tokens in ${r.duration}s · prefill ${prefillSecs}s · ${r.avg_tps} tok/s decode">` +
      `<span class="tl-prefill" style="width:${prefillPx}px"></span>` +
      `<span class="tl-decode" style="width:${decodePx}px"></span>` +
      `</span>` +
      `<span>${fmtK(r.tokens)} tok</span>`;
    tlEl.appendChild(row);
  }
}

// --- main loop -------------------------------------------------------------------------

function frame(nowMs) {
  requestAnimationFrame(frame);
  const now = nowMs / 1000;
  const dt = Math.min(0.1, (nowMs - lastFrame) / 1000);
  lastFrame = nowMs;
  if (document.hidden || !W) return;
  drawFlow(now, dt);
}

window.addEventListener("resize", resize);
resize();
loadAnatomy().then(() => pollMind());
setInterval(loadAnatomy, 30000);
setInterval(pollMind, 500);
requestAnimationFrame(frame);