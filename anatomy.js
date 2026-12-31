"use strict";

// Live anatomy view: the model's REAL structure (parsed from GGUF metadata
// by the server) with live signals from llama-server driving the motion.
//
// Honesty note: the skeleton is the actual architecture — layer count,
// attention types, MoE configuration all come from the model file. The
// animation shows pipeline phases (prefill sweep, decode loop) at measured
// rates. Internal activations are not observable and are not depicted.

const canvas = document.getElementById("stack-canvas");
const ctx = canvas.getContext("2d");
const tooltipEl = document.getElementById("tooltip");
const phaseBadge = document.getElementById("phase-badge");

const C = {
  recurrent: "#39c5cf",
  full: "#58a6ff",
  moe: "#d29922",
  shared: "#bc8cff",
  embed: "#3fb950",
  mtp: "#3fb950",
  dim: "#939cab",
  grid: "#232a35",
};

let W = 0;
let H = 0;
let meta = null; // parsed GGUF metadata
let mind = null; // latest /mind payload
let lastFrame = performance.now();
let mouse = { x: -1, y: -1 };
let hovered = null;
let waveFlash = 0; // brief flash when a prefill completes
let prevPhase = "idle";
let loopPhase = 0; // decode loop: 1 revolution = 10 tokens
let anim = { prefill: 0, decode: 0 }; // smoothed activity levels

// --- data loading -------------------------------------------------------------

async function loadAnatomy() {
  try {
    const res = await fetch("/anatomy-data", { cache: "no-store" });
    if (res.ok) meta = await res.json();
  } catch {
    /* retry on next poll */
  }
}

async function pollMind() {
  try {
    const res = await fetch("/mind", { cache: "no-store" });
    if (res.ok) {
      mind = await res.json();
      updateRail();
      updateRibbon();
    }
  } catch {
    /* keep last snapshot */
  }
}

// --- layer model ----------------------------------------------------------------

function layers() {
  if (!meta) return [];
  const m = meta.meta;
  const n = m["qwen4exp.block_count"] || 0;
  const recurrent = m["qwen4exp.attention.recurrent_layers"] || [];
  const compress = m["qwen4exp.attention.compress_ratios"] || [];
  const ple = m["qwen4exp.ple.layers"] || [];
  const out = [];
  for (let i = 0; i < n; i++) {
    out.push({
      index: i,
      recurrent: !!recurrent[i],
      compress: compress[i] || 0,
      ple: ple.includes(i),
    });
  }
  return out;
}

function moeInfo() {
  const m = meta ? meta.meta : {};
  return {
    count: m["qwen4exp.expert_count"] || 0,
    used: m["qwen4exp.expert_used_count"] || 0,
    heads: m["qwen4exp.attention.head_count"] || 0,
    kv: m["qwen4exp.attention.head_count_kv"] || 0,
    indexer: m["qwen4exp.attention.indexer.top_k"] || 0,
    mtp: m["qwen4exp.nextn_predict_layers"] || 0,
  };
}

// --- canvas layout ----------------------------------------------------------------

let rects = []; // hover targets: {kind, ...geometry, title, lines[]}

function resize() {
  const dpr = window.devicePixelRatio || 1;
  W = canvas.clientWidth || 300;
  H = canvas.clientHeight || 300;
  canvas.width = Math.round(W * dpr);
  canvas.height = Math.round(H * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}

function layout() {
  const ls = layers();
  const n = ls.length || 41;
  const topM = 74; // MTP head + loop clearance
  const botM = 64; // embedding + legend
  const stackH = Math.max(60, H - topM - botM);
  const gap = Math.min(3, stackH / n * 0.25);
  const barH = Math.max(2, stackH / n - gap);
  const barW = Math.min(300, Math.max(140, W * 0.3));
  const cx = W * 0.42;
  const embedH = 14;
  const embedY = H - botM + 18; // embedding bar top
  const mtpY = topM - 34;

  rects = [];
  const positions = [];
  for (let i = 0; i < n; i++) {
    // layer 0 at the bottom, growing upward
    const y = embedY - (i + 1) * (barH + gap) - 6;
    positions.push(y);
    const L = ls[i] || { index: i, recurrent: true, compress: 0, ple: false };
    const color = L.recurrent ? C.recurrent : C.full;
    const lines = [
      L.recurrent
        ? "recurrent (linear) attention"
        : `full attention · KV ×${L.compress || 1} compressed`,
      `MoE ${moeInfo().count}→${moeInfo().used} + shared expert`,
    ];
    if (!L.recurrent) {
      lines.push(
        `GQA ${moeInfo().heads}/${moeInfo().kv} heads · indexer top-${moeInfo().indexer}`
      );
    }
    if (L.ple) lines.push("PLE: per-layer input embedding");
    rects.push({
      kind: "layer",
      layerIndex: i,
      x: cx - barW / 2,
      y,
      w: barW,
      h: barH,
      title: `Layer ${i}`,
      lines,
      color,
    });
  }
  rects.push({
    kind: "embed",
    x: cx - barW / 2 - 20,
    y: embedY,
    w: barW + 40,
    h: embedH,
    title: "Token embedding",
    lines: ["all tokens start and end here", "PLE feeds a per-layer input into layer 1"],
    color: C.embed,
  });
  rects.push({
    kind: "mtp",
    x: cx - 16,
    y: mtpY - 16,
    w: 32,
    h: 32,
    title: "MTP draft head",
    lines: ["speculative decoding", "flicker = live acceptance rate"],
    color: C.mtp,
  });

  return { ls, n, cx, barW, barH, gap, positions, embedY, embedH, mtpY, stackTop: positions[positions.length - 1] };
}

// --- drawing ------------------------------------------------------------------------

function bez(p0, p1, p2, p3, t) {
  const it = 1 - t;
  return {
    x: it * it * it * p0.x + 3 * it * it * t * p1.x + 3 * it * t * t * p2.x + t * t * t * p3.x,
    y: it * it * it * p0.y + 3 * it * it * t * p1.y + 3 * it * t * t * p2.y + t * t * t * p3.y,
  };
}

function draw(now, dt) {
  ctx.clearRect(0, 0, W, H);
  const L = layout();
  const phase = mind ? mind.phase : "unknown";
  const tps = mind && mind.tps != null ? mind.tps : 0;
  const open = mind && mind.requests ? mind.requests.open : null;

  // smoothed activity targets
  const tPrefill = phase === "prefill" ? 1 : 0;
  const tDecode = phase === "decoding" ? 1 : 0;
  anim.prefill += (tPrefill - anim.prefill) * Math.min(1, dt * 5);
  anim.decode += (tDecode - anim.decode) * Math.min(1, dt * 5);

  const stackH = L.embedY - L.stackTop;
  const spec = mind && mind.spec_accept != null ? mind.spec_accept : null;

  // --- decode loop (behind everything) ---
  const loopRight = L.cx + L.barW / 2 + 90;
  const p0 = { x: L.cx + 18, y: L.mtpY };
  const p1 = { x: loopRight, y: L.mtpY };
  const p2 = { x: loopRight, y: L.embedY + 7 };
  const p3 = { x: L.cx + L.barW / 2 + 24, y: L.embedY + 7 };
  ctx.strokeStyle = C.mtp;
  ctx.globalAlpha = 0.12 + 0.35 * anim.decode;
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.moveTo(p0.x, p0.y);
  ctx.bezierCurveTo(p1.x, p1.y, p2.x, p2.y, p3.x, p3.y);
  ctx.stroke();

  if (anim.decode > 0.05 && tps > 0) {
    loopPhase += dt * (tps / 10); // one revolution = 10 tokens
    for (const off of [0, 0.33, 0.66]) {
      const t = (loopPhase + off) % 1;
      const p = bez(p0, p1, p2, p3, t);
      const flicker = spec == null ? 1 : 0.55 + 0.45 * Math.abs(Math.sin(now * 9 + off * 20)) * spec + (1 - spec) * 0.3;
      ctx.globalAlpha = Math.min(1, anim.decode) * 0.9 * flicker;
      ctx.fillStyle = C.mtp;
      ctx.shadowBlur = 10;
      ctx.shadowColor = C.mtp;
      ctx.beginPath();
      ctx.arc(p.x, p.y, 3, 0, Math.PI * 2);
      ctx.fill();
      ctx.shadowBlur = 0;
    }
    ctx.globalAlpha = 0.75;
    ctx.fillStyle = C.dim;
    ctx.font = "10px system-ui, sans-serif";
    ctx.textAlign = "left";
    ctx.fillText("1 orbit = 10 tokens", loopRight + 10, (L.mtpY + L.embedY) / 2);
  }

  // --- layer stack ---
  const ls = layers();
  const layerRects = rects.filter((r) => r.kind === "layer");
  const freshDone = open ? open.fresh_prompt || 0 : 0;
  // The exact fresh count is real; the wave POSITION is an estimate — the
  // total prompt size isn't known until prefill finishes, so we approximate
  // it from how big recent turns' fresh prompts have been.
  const recentFresh = ((mind && mind.requests && mind.requests.completed) || [])
    .slice(-8)
    .map((r) => r.prompt_tokens || 0)
    .filter((n) => n > 0)
    .sort((a, b) => a - b);
  const medianFresh = recentFresh.length
    ? recentFresh[Math.floor(recentFresh.length / 2)]
    : 0;
  const estTotal = Math.max(freshDone, medianFresh, 256);
  const waveP =
    phase === "prefill"
      ? Math.min(1, freshDone / estTotal)
      : anim.prefill > 0.5
        ? 1
        : 0;

  for (const r of layerRects) {
    const relY = (L.embedY - r.y - r.h) / stackH; // 0 bottom → 1 top
    const lit =
      phase === "prefill"
        ? relY <= waveP
          ? 1
          : 0.18
        : 0.3 + 0.7 * anim.decode;
    const breathe = 0.04 * Math.sin(now * 1.2 + r.layerIndex * 0.4);
    const alpha = Math.max(0.12, Math.min(1, lit + breathe));
    ctx.globalAlpha = alpha;
    ctx.fillStyle = r.color;
    roundRect(r.x, r.y, r.w, r.h, 2);
    ctx.fill();
    // MoE marker + shared-expert sliver
    ctx.globalAlpha = alpha * 0.9;
    ctx.fillStyle = C.moe;
    ctx.fillRect(r.x + r.w + 4, r.y + r.h / 2 - 1.5, 3, 3);
    ctx.fillStyle = C.shared;
    ctx.fillRect(r.x + r.w + 9, r.y + 1, 2, r.h - 2);
  }

  // full-attention ×N badges, PLE markers, layer index labels
  ctx.font = "9px system-ui, sans-serif";
  for (const r of layerRects) {
    const Lr = ls[r.layerIndex];
    if (!Lr) continue;
    if (!Lr.recurrent && Lr.compress) {
      ctx.globalAlpha = 0.7;
      ctx.fillStyle = C.dim;
      ctx.textAlign = "left";
      ctx.fillText(`×${Lr.compress}`, r.x + r.w + 14, r.y + r.h / 2 + 3);
    }
    if (Lr.ple) {
      ctx.globalAlpha = 0.9;
      ctx.fillStyle = C.embed;
      ctx.beginPath();
      ctx.arc(r.x - 10, r.y + r.h / 2, 3, 0, Math.PI * 2);
      ctx.fill();
    }
    if (r.layerIndex % 8 === 0) {
      ctx.globalAlpha = 0.55;
      ctx.fillStyle = C.dim;
      ctx.textAlign = "right";
      ctx.fillText(`L${r.layerIndex}`, r.x - 18, r.y + r.h / 2 + 3);
    }
  }

  // --- prefill wave ---
  if (phase === "prefill" || waveFlash > 0) {
    const y = L.embedY - waveP * stackH;
    const grad = ctx.createLinearGradient(0, y - 10, 0, y + 10);
    grad.addColorStop(0, "rgba(88,166,255,0)");
    grad.addColorStop(0.5, `rgba(88,166,255,${0.55 * Math.max(anim.prefill, waveFlash)})`);
    grad.addColorStop(1, "rgba(88,166,255,0)");
    ctx.globalAlpha = 1;
    ctx.fillStyle = grad;
    ctx.fillRect(L.cx - L.barW / 2 - 26, y - 10, L.barW + 70, 20);
    ctx.fillStyle = "#58a6ff";
    ctx.font = "10px system-ui, sans-serif";
    ctx.textAlign = "left";
    ctx.fillText(`${freshDone} fresh tokens`, L.cx + L.barW / 2 + 24, y + 3);
    if (waveFlash > 0) waveFlash = Math.max(0, waveFlash - dt * 2.5);
  }

  // --- embedding + MTP ---
  for (const r of rects) {
    if (r.kind === "embed") {
      ctx.globalAlpha = 0.5 + 0.5 * Math.max(anim.decode, anim.prefill * 0.6);
      ctx.fillStyle = r.color;
      roundRect(r.x, r.y, r.w, r.h, 3);
      ctx.fill();
    } else if (r.kind === "mtp") {
      const glow = Math.min(1, tps / 100);
      ctx.globalAlpha = 0.35 + 0.65 * Math.max(glow, anim.decode * 0.7);
      ctx.shadowBlur = 6 + 18 * glow;
      ctx.shadowColor = r.color;
      ctx.fillStyle = r.color;
      ctx.beginPath();
      ctx.arc(r.x + 16, r.y + 16, 9 + 3 * glow, 0, Math.PI * 2);
      ctx.fill();
      ctx.shadowBlur = 0;
    }
  }

  // --- labels + legend ---
  ctx.globalAlpha = 0.8;
  ctx.fillStyle = C.dim;
  ctx.font = "10px system-ui, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText("embedding", L.cx, L.embedY + 30);
  ctx.fillText("MTP head", L.cx, L.mtpY - 26);

  drawLegend();

  // phase transitions
  if (prevPhase === "prefill" && phase !== "prefill") waveFlash = 1;
  prevPhase = phase;
  ctx.globalAlpha = 1;
}

function drawLegend() {
  const m = moeInfo();
  const items = [
    [C.recurrent, "recurrent attention"],
    [C.full, `full attention (every ${meta ? meta.meta["qwen4exp.full_attention_interval"] : 4}th)`],
    [C.moe, `MoE ${m.count}→${m.used}`],
    [C.shared, "shared expert"],
    [C.embed, "embedding / PLE"],
  ];
  ctx.font = "10px system-ui, sans-serif";
  ctx.textAlign = "left";
  let x = 16;
  const y = H - 14;
  for (const [color, label] of items) {
    ctx.globalAlpha = 0.9;
    ctx.fillStyle = color;
    ctx.fillRect(x, y - 7, 8, 8);
    ctx.fillStyle = C.dim;
    ctx.fillText(label, x + 12, y);
    x += 12 + ctx.measureText(label).width + 22;
    if (x > W - 120) {
      x = 16;
    }
  }
}

function roundRect(x, y, w, h, r) {
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, r);
}

// --- rail + ribbon --------------------------------------------------------------------

function fmtK(n) {
  if (n == null) return "–";
  if (n >= 100000) return `${Math.round(n / 1000)}k`;
  if (n >= 1000) return `${(n / 1000).toFixed(1)}k`;
  return String(n);
}

function set(id, text) {
  const el = document.getElementById(id);
  if (el) el.textContent = text;
}

function updateRail() {
  const m = mind;
  if (!m) return;
  phaseBadge.textContent = m.phase;
  phaseBadge.className =
    "phase-badge" +
    (m.phase === "decoding" ? " decoding" : m.phase === "prefill" ? " prefill" : "");

  const open = m.requests ? m.requests.open : null;
  const completed = (m.requests && m.requests.completed) || [];
  const last = completed.length ? completed[completed.length - 1] : null;

  // context window bar
  const window_ = m.context_window || (meta ? meta.meta["qwen4exp.context_length"] : 0);
  const rec = open || last;
  let total = rec ? rec.context_tokens : null;
  if (!total) {
    // fully-cached requests can lack a context total; walk back to the
    // last known one (the window only grows between turns).
    for (let i = completed.length - 1; i >= 0; i--) {
      if (completed[i].context_tokens) {
        total = completed[i].context_tokens;
        break;
      }
    }
  }
  const cachedEl = document.getElementById("ctx-cached");
  const freshEl = document.getElementById("ctx-fresh");
  const ticksEl = document.getElementById("ctx-ticks");
  if (total && window_) {
    const usedPct = Math.min(100, (total / window_) * 100);
    const fresh = open ? open.fresh_prompt || 0 : last.prompt_tokens || 0;
    const cachedN = Math.max(0, total - fresh);
    cachedEl.style.width = `${(cachedN / window_) * 100}%`;
    freshEl.style.left = `${(cachedN / window_) * 100}%`;
    freshEl.style.width = `${(fresh / window_) * 100}%`;
    cachedEl.parentElement.style.setProperty("--used", `${usedPct}%`);
    // growth ticks from recent completed requests
    ticksEl.textContent = "";
    for (const r of completed.slice(-8)) {
      if (!r.context_tokens || !window_) continue;
      const s = document.createElement("span");
      s.style.left = `${Math.min(100, (r.context_tokens / window_) * 100)}%`;
      ticksEl.appendChild(s);
    }
    set(
      "ctx-label",
      `${fmtK(total)} / ${fmtK(window_)} · last turn ${fmtK(fresh)} fresh` +
        (last && last.cached_ratio != null
          ? ` (${Math.round(last.cached_ratio * 100)}% cached)`
          : "")
    );
  } else {
    cachedEl.style.width = "0";
    freshEl.style.width = "0";
    set("ctx-label", "no request seen yet");
  }

  // live signals
  const prefillLive = m.prefill_tps;
  set(
    "sg-prefill",
    m.phase === "prefill"
      ? prefillLive != null
        ? `${Math.round(prefillLive)} tok/s (live)`
        : "measuring…"
      : last && last.prefill_tps != null
        ? `${Math.round(last.prefill_tps)} tok/s (last)`
        : "–"
  );
  set(
    "sg-decode",
    m.active && m.phase !== "prefill"
      ? m.tps != null
        ? `${m.tps.toFixed(1)} tok/s (live)`
        : "–"
      : last
        ? `${last.avg_tps.toFixed(1)} tok/s (last)`
        : "–"
  );
  set("sg-e2e", last && last.e2e_tps != null ? `${Math.round(last.e2e_tps)} tok/s` : "–");
  const cr = open && open.cached_ratio != null ? open.cached_ratio : last ? last.cached_ratio : null;
  set("sg-cache", cr != null ? `${Math.round(cr * 100)}%` : "–");
  set("sg-spec", m.spec_accept != null ? `${Math.round(m.spec_accept * 100)}%` : "–");
  set(
    "sg-gpu",
    m.gpu_load && m.gpu_load.length
      ? m.gpu_load.map((g) => (g == null ? "–" : `${Math.round(g)}%`)).join(" · ")
      : "–"
  );
}

function updateRibbon() {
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

// --- interactivity -------------------------------------------------------------------

canvas.addEventListener("mousemove", (e) => {
  mouse.x = e.clientX;
  mouse.y = e.clientY;
});
canvas.addEventListener("mouseleave", () => {
  mouse.x = -1;
  mouse.y = -1;
});

function updateHover() {
  hovered = null;
  if (mouse.x >= 0) {
    for (const r of rects) {
      if (
        mouse.x >= r.x && mouse.x <= r.x + r.w &&
        mouse.y >= r.y && mouse.y <= r.y + r.h
      ) {
        hovered = r;
        break;
      }
    }
  }
  if (!hovered) {
    tooltipEl.hidden = true;
    return;
  }
  const spec = mind && mind.spec_accept != null ? `${Math.round(mind.spec_accept * 100)}%` : "–";
  const lines = hovered.lines.slice();
  if (hovered.kind === "mtp") lines[0] = `speculative decoding · acceptance ${spec}`;
  tooltipEl.hidden = false;
  tooltipEl.style.left = `${Math.min(window.innerWidth - 300, mouse.x + 14)}px`;
  tooltipEl.style.top = `${Math.min(window.innerHeight - 110, mouse.y + 14)}px`;
  tooltipEl.innerHTML =
    `<div class="tt-title" style="color:${hovered.color}">${hovered.title}</div>` +
    lines.map((l) => `<div class="tt-dim">${l}</div>`).join("");
}

// --- main loop ------------------------------------------------------------------------

function frame(nowMs) {
  requestAnimationFrame(frame);
  const now = nowMs / 1000;
  const dt = Math.min(0.1, (nowMs - lastFrame) / 1000);
  lastFrame = nowMs;
  if (document.hidden || !W) return;
  draw(now, dt);
  updateHover();
}

window.addEventListener("resize", resize);
resize();
loadAnatomy().then(() => pollMind());
setInterval(loadAnatomy, 30000); // model files rarely change; cheap anyway
setInterval(pollMind, 500);
requestAnimationFrame(frame);