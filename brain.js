"use strict";

// Symbolic, real-time view of the model's observable inference pipeline.
//
// Honesty note: every glow intensity and particle stream is driven by a real
// measured signal from the local llama-server — inference phase, output token
// rate, KV-cache reuse, speculative-decode acceptance — plus real agent stage
// events posted to /pulse. The internal neural activations of the model are
// NOT observable from outside the server, so the node/region layout is purely
// artistic. See the disclaimer on the page.

const canvas = document.getElementById("brain-canvas");
const ctx = canvas.getContext("2d");
const tooltipEl = document.getElementById("tooltip");
const phaseBadge = document.getElementById("phase-badge");

const REGIONS = [
  { id: "input",     name: "Input & perception",     color: "#58a6ff", metric: "prompt ingestion (prefill phase)",   pos: [0.09, 0.46] },
  { id: "memory",    name: "Memory & context",       color: "#39c5cf", metric: "KV-cache reuse of the prompt",       pos: [0.26, 0.24] },
  { id: "reasoning", name: "Reasoning & processing", color: "#d29922", metric: "decode phase (thinking tokens)",     pos: [0.45, 0.52] },
  { id: "knowledge", name: "Knowledge connections",  color: "#bc8cff", metric: "speculative-decode acceptance",      pos: [0.63, 0.22] },
  { id: "decision",  name: "Decision making",        color: "#f0564d", metric: "agent stage events (tool calls)",    pos: [0.55, 0.74] },
  { id: "response",  name: "Response generation",    color: "#3fb950", metric: "output token rate",                  pos: [0.86, 0.40] },
];

// Pipeline pathways between regions (source → target).
const EDGES = [
  ["input", "memory"], ["input", "reasoning"],
  ["memory", "reasoning"], ["memory", "knowledge"],
  ["reasoning", "knowledge"], ["reasoning", "decision"],
  ["knowledge", "response"], ["decision", "response"], ["reasoning", "response"],
];

const NODES_PER_REGION = 7;
const regionById = {};
for (const r of REGIONS) regionById[r.id] = r;

let W = 0;
let H = 0;
let NODES = [];
let particles = [];
let mind = null;
let pinned = null;
let hovered = null;
let mouse = { x: -1, y: -1 };
let lastFrame = performance.now();

function rand(seed) {
  const x = Math.sin(seed * 127.1 + 311.7) * 43758.5453;
  return x - Math.floor(x);
}

function resize() {
  const dpr = window.devicePixelRatio || 1;
  W = window.innerWidth;
  H = window.innerHeight;
  canvas.width = Math.round(W * dpr);
  canvas.height = Math.round(H * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  layout();
}

function layout() {
  NODES = [];
  const base = Math.min(W, H) * 0.085;
  REGIONS.forEach((r, ri) => {
    r.cx = r.pos[0] * W;
    r.cy = r.pos[1] * H;
    r.act = 0;
    r.nodes = [];
    for (let i = 0; i < NODES_PER_REGION; i++) {
      const a = (i / NODES_PER_REGION) * Math.PI * 2 + ri * 1.7;
      const rr = i === 0 ? 0 : base * (0.5 + 0.5 * rand(ri * 31 + i));
      r.nodes.push({
        id: `${r.id}-${i}`,
        region: r.id,
        x: r.cx + Math.cos(a) * rr,
        y: r.cy + Math.sin(a) * rr * 0.8,
        r: i === 0 ? 5 : 3,
        glow: 0,
      });
    }
    NODES.push(...r.nodes);
  });
}

// --- live data -----------------------------------------------------------------

async function pollMind() {
  try {
    const res = await fetch("/mind", { cache: "no-store" });
    if (res.ok) {
      mind = await res.json();
      updateLegend();
    }
  } catch {
    /* keep the last snapshot; activity decays on its own */
  }
}

function decisionHeat(m) {
  const now = Date.now() / 1000;
  for (const e of m.events || []) {
    if (e.stage === "decision" && now - e.t < 6) return 1;
  }
  return 0;
}

// Target activity (0..1) per region, from the live signal that drives it.
function regionTarget(id, m) {
  if (!m) return 0;
  switch (id) {
    case "input":
      return m.phase === "prefill" ? 1 : 0;
    case "memory": {
      const c = m.cache_ratio ?? 0;
      return m.active ? Math.min(1, c * 1.2 + 0.15) : Math.min(1, c * 0.5);
    }
    case "reasoning":
      return m.phase === "decoding" ? 1 : 0;
    case "knowledge": {
      const s = m.spec_accept ?? 0;
      return m.phase === "decoding" ? s : s * 0.35;
    }
    case "decision":
      return decisionHeat(m);
    case "response":
      return m.phase === "decoding" ? Math.min(1, (m.tps ?? 0) / 90) : 0;
  }
  return 0;
}

function regionValue(id, m) {
  if (!m || m.phase === "offline") return "llama-server offline";
  switch (id) {
    case "input":
      return m.phase === "prefill" ? "prefilling prompt" : `phase: ${m.phase}`;
    case "memory":
      return m.cache_ratio == null
        ? "no prompt seen yet"
        : `${Math.round(m.cache_ratio * 100)}% of prompt reused from cache`;
    case "reasoning":
      return m.phase === "decoding"
        ? "decoding (thinking + drafting)"
        : `phase: ${m.phase}`;
    case "knowledge":
      return m.spec_accept == null
        ? "no drafts yet"
        : `${Math.round(m.spec_accept * 100)}% of draft tokens accepted`;
    case "decision": {
      const evs = (m.events || []).filter((e) => e.stage === "decision");
      const last = evs[evs.length - 1];
      return last
        ? `${Math.round(Date.now() / 1000 - last.t)}s ago: ${last.detail || "stage event"}`
        : "no agent stage events yet";
    }
    case "response":
      return m.tps == null ? "idle" : `${m.tps.toFixed(1)} tok/s out`;
  }
  return "";
}

function set(id, text) {
  document.getElementById(id).textContent = text;
}

function updateLegend() {
  const m = mind;
  phaseBadge.textContent = m ? m.phase : "—";
  phaseBadge.className =
    "phase-badge" +
    (m && m.phase === "decoding" ? " decoding" : m && m.phase === "prefill" ? " prefill" : "");
  set("lg-phase", m ? m.phase : "—");
  set("lg-tps", m && m.tps != null ? m.tps.toFixed(1) : "—");
  set("lg-cache", m && m.cache_ratio != null ? `${Math.round(m.cache_ratio * 100)}%` : "—");
  set("lg-spec", m && m.spec_accept != null ? `${Math.round(m.spec_accept * 100)}%` : "—");
  set(
    "lg-gpu",
    m && m.gpu_load && m.gpu_load.length
      ? m.gpu_load.map((g) => (g == null ? "–" : `${Math.round(g)}%`)).join(" · ")
      : "—"
  );
  const evs = m && m.events ? m.events[m.events.length - 1] : null;
  set("lg-event", evs ? `${evs.stage}${evs.detail ? `: ${evs.detail}` : ""}` : "—");
}

// --- drawing -------------------------------------------------------------------

function edgeCurve(ra, rb) {
  const mx = (ra.cx + rb.cx) / 2;
  const my = (ra.cy + rb.cy) / 2;
  const dx = rb.cx - ra.cx;
  const dy = rb.cy - ra.cy;
  return { cx: mx - dy * 0.12, cy: my + dx * 0.12 };
}

function drawEdges() {
  for (const [a, b] of EDGES) {
    const ra = regionById[a];
    const rb = regionById[b];
    const act = Math.max(ra.act, rb.act);
    const c = edgeCurve(ra, rb);
    ctx.strokeStyle = ra.color;
    ctx.globalAlpha = 0.06 + 0.3 * act;
    ctx.lineWidth = 1 + act * 1.2;
    ctx.beginPath();
    ctx.moveTo(ra.cx, ra.cy);
    ctx.quadraticCurveTo(c.cx, c.cy, rb.cx, rb.cy);
    ctx.stroke();
  }
  // intra-region rings
  for (const r of REGIONS) {
    ctx.strokeStyle = r.color;
    ctx.globalAlpha = 0.05 + 0.25 * r.act;
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let i = 0; i < r.nodes.length; i++) {
      const p = r.nodes[i];
      const q = r.nodes[(i + 1) % r.nodes.length];
      ctx.moveTo(p.x, p.y);
      ctx.lineTo(q.x, q.y);
    }
    ctx.stroke();
  }
  ctx.globalAlpha = 1;
}

function spawnParticles(dt) {
  for (const [a, b] of EDGES) {
    const src = regionById[a];
    if (src.act > 0.2 && Math.random() < src.act * dt * 9) {
      particles.push({ a, b, t: 0, dur: 0.6 + Math.random() * 0.7 });
    }
  }
}

function drawParticles(dt) {
  const keep = [];
  for (const p of particles) {
    p.t += dt / p.dur;
    if (p.t >= 1) {
      // arrival lights up a node in the target region
      const r = regionById[p.b];
      r.nodes[Math.floor(Math.random() * r.nodes.length)].glow = 1;
      continue;
    }
    const ra = regionById[p.a];
    const rb = regionById[p.b];
    const c = edgeCurve(ra, rb);
    const t = p.t;
    const it = 1 - t;
    const x = it * it * ra.cx + 2 * it * t * c.cx + t * t * rb.cx;
    const y = it * it * ra.cy + 2 * it * t * c.cy + t * t * rb.cy;
    const color = rb.color;
    ctx.shadowBlur = 12;
    ctx.shadowColor = color;
    ctx.fillStyle = color;
    ctx.globalAlpha = 0.9;
    ctx.beginPath();
    ctx.arc(x, y, 2.2, 0, Math.PI * 2);
    ctx.fill();
    keep.push(p);
  }
  particles = keep;
  ctx.shadowBlur = 0;
  ctx.globalAlpha = 1;
}

function drawNodes(now) {
  for (const n of NODES) {
    const r = regionById[n.region];
    n.glow *= 0.95;
    const breathe = 0.1 + 0.05 * Math.sin(now * 1.4 + n.x * 0.05 + n.y * 0.03);
    const glow = Math.min(1, Math.max(r.act * 0.9, n.glow, breathe));
    const radius = n.r * (1 + glow * 1.1);
    ctx.globalAlpha = 0.3 + 0.7 * glow;
    ctx.shadowBlur = 6 + 22 * glow;
    ctx.shadowColor = r.color;
    ctx.fillStyle = r.color;
    ctx.beginPath();
    ctx.arc(n.x, n.y, radius, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.shadowBlur = 0;
  ctx.globalAlpha = 1;
}

function drawLabels() {
  ctx.font = "600 13px system-ui, sans-serif";
  ctx.textAlign = "center";
  for (const r of REGIONS) {
    ctx.globalAlpha = 0.45 + 0.55 * r.act;
    ctx.fillStyle = r.act > 0.35 ? r.color : "#939cab";
    ctx.fillText(r.name, r.cx, r.cy + Math.min(W, H) * 0.085 + 24);
  }
  ctx.globalAlpha = 1;
}

// --- interactivity ----------------------------------------------------------------

const legendPanel = document.getElementById("legend");
document.getElementById("legend-title").addEventListener("click", () => {
  legendPanel.classList.toggle("collapsed");
});

const demoBtn = document.getElementById("demo-btn");
demoBtn.addEventListener("click", async () => {
  demoBtn.disabled = true;
  const label = demoBtn.textContent;
  demoBtn.textContent = "queueing…";
  try {
    await fetch("/demo?tokens=1200", { cache: "no-store" });
  } catch {
    /* the slot may already be busy; the view will show it anyway */
  }
  setTimeout(() => {
    demoBtn.disabled = false;
    demoBtn.textContent = label;
  }, 4000);
});

canvas.addEventListener("mousemove", (e) => {
  mouse.x = e.clientX;
  mouse.y = e.clientY;
});
canvas.addEventListener("mouseleave", () => {
  mouse.x = -1;
  mouse.y = -1;
});
canvas.addEventListener("click", () => {
  pinned = pinned === null ? hovered : null;
});

function updateHover() {
  hovered = null;
  if (mouse.x >= 0) {
    let best = 20;
    for (const n of NODES) {
      const d = Math.hypot(n.x - mouse.x, n.y - mouse.y);
      if (d < best) {
        best = d;
        hovered = n.id;
      }
    }
  }
  const id = pinned || hovered;
  if (!id) {
    tooltipEl.hidden = true;
    return;
  }
  const n = NODES.find((x) => x.id === id);
  if (!n) {
    tooltipEl.hidden = true;
    return;
  }
  const r = regionById[n.region];
  tooltipEl.hidden = false;
  tooltipEl.style.left = `${Math.min(W - 270, mouse.x + 14)}px`;
  tooltipEl.style.top = `${Math.min(H - 100, mouse.y + 14)}px`;
  tooltipEl.innerHTML =
    `<div class="tt-region" style="color:${r.color}">${r.name}</div>` +
    `<div class="tt-metric">${r.metric}</div>` +
    `<div>${regionValue(n.region, mind)}</div>` +
    `<div class="tt-metric">node ${n.id}${pinned ? " · pinned (click to unpin)" : ""}</div>`;
}

// --- main loop --------------------------------------------------------------------

function frame(nowMs) {
  requestAnimationFrame(frame);
  if (document.hidden) {
    lastFrame = nowMs;
    return;
  }
  const now = nowMs / 1000;
  const dt = Math.min(0.1, (nowMs - lastFrame) / 1000);
  lastFrame = nowMs;

  ctx.clearRect(0, 0, W, H);

  for (const r of REGIONS) {
    const target = regionTarget(r.id, mind);
    r.act += (target - r.act) * Math.min(1, dt * 3.2);
  }

  drawEdges();
  spawnParticles(dt);
  drawParticles(dt);
  drawNodes(now);
  drawLabels();
  updateHover();
}

window.addEventListener("resize", resize);
resize();
pollMind();
setInterval(pollMind, 500);
requestAnimationFrame(frame);
