'use strict';

/* ============================================================
   BUBBA/TRAIN — local dashboard
   No frameworks, no CDN. API contract: TrainWebsite/CONTRACT.md
   ============================================================ */

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

const PALETTE = {
  blue: '#4cc2ff',
  teal: '#22d3a6',
  amber: '#e3b341',
  purple: '#bc8cff',
  red: '#f85149',
  pink: '#ff7b9c',
  gray: '#8b97a6',
};

const VIEWS = ['overview', 'new', 'datasets', 'runs', 'export', 'doctor'];
const TITLES = {
  overview: 'Overview',
  new: 'New run',
  datasets: 'Datasets',
  runs: 'Runs',
  export: 'Export',
  doctor: 'Doctor',
};
const ACTIVE_STATES = new Set(['queued', 'starting', 'running', 'stopping']);
const RUN_STATE_CLASS = {
  queued: 'warn',
  starting: 'warn',
  running: 'ok',
  stopping: 'warn',
  stopped: 'warn',
  completed: 'done',
  failed: 'bad',
};

const S = {
  view: 'overview',
  health: null,
  gpu: null,
  gpuHistory: [],
  models: [],
  datasets: [],
  datasetJobs: [],
  searchResults: [],
  modelsError: null,
  datasetsError: null,
  datasetInfo: null,
  selectedDataset: null,
  runs: [],
  runId: null,
  run: null,
  metrics: [],
  logText: '',
  logOffset: 0,
  metricsOffset: 0,
  logFilter: '',
  sse: null,
  sort: { key: 'created_at', dir: 'desc' },
  compareIds: [],
  exportRunId: null,
  exportPoll: null,
  doctorPoll: null,
  loading: new Set(),
};

/* ---------------- tiny DOM helpers ---------------- */

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props || {})) {
    if (value === undefined || value === null) continue;
    if (key === 'class') node.className = value;
    else if (key === 'text') node.textContent = value;
    else if (key === 'dataset') Object.assign(node.dataset, value);
    else if (key === 'attrs') {
      for (const [name, v] of Object.entries(value)) {
        if (v !== undefined && v !== null) node.setAttribute(name, String(v));
      }
    } else if (key.startsWith('on') && typeof value === 'function') {
      node.addEventListener(key.slice(2).toLowerCase(), value);
    } else {
      node[key] = value;
    }
  }
  for (const child of children.flat(4)) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

function setText(sel, text) {
  const node = typeof sel === 'string' ? $(sel) : sel;
  if (node) node.textContent = text === undefined || text === null ? '—' : String(text);
}

function clear(node) {
  if (node) node.replaceChildren();
}

function debounce(fn, ms) {
  let t = 0;
  return (...args) => {
    clearTimeout(t);
    t = setTimeout(() => fn(...args), ms);
  };
}

/* ---------------- formatting ---------------- */

const intFmt = new Intl.NumberFormat('en-US');
const compactFmt = new Intl.NumberFormat('en-US', { notation: 'compact', maximumFractionDigits: 2 });

function isNum(v) {
  return typeof v === 'number' && Number.isFinite(v);
}
function fmtNum(v, digits = 2) {
  return isNum(v) ? v.toFixed(digits) : '—';
}
function fmtInt(v) {
  return isNum(v) ? intFmt.format(Math.round(v)) : '—';
}
function fmtCompact(v) {
  return isNum(v) ? compactFmt.format(v) : '—';
}
function fmtParams(v) {
  if (!isNum(v)) return '—';
  if (v >= 1e9) return `${(v / 1e9).toFixed(2)}B`;
  if (v >= 1e6) return `${(v / 1e6).toFixed(1)}M`;
  if (v >= 1e3) return `${(v / 1e3).toFixed(1)}K`;
  return String(v);
}
function fmtBytes(v) {
  if (!isNum(v) || v < 0) return '—';
  if (v >= 1024 ** 4) return `${(v / 1024 ** 4).toFixed(2)} TB`;
  if (v >= 1024 ** 3) return `${(v / 1024 ** 3).toFixed(2)} GB`;
  if (v >= 1024 ** 2) return `${(v / 1024 ** 2).toFixed(1)} MB`;
  if (v >= 1024) return `${(v / 1024).toFixed(1)} KB`;
  return `${v} B`;
}
function fmtDur(seconds) {
  if (!isNum(seconds) || seconds < 0) return '—';
  const s = Math.round(seconds);
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m ${String(s % 60).padStart(2, '0')}s`;
  const h = Math.floor(m / 60);
  return `${h}h ${String(m % 60).padStart(2, '0')}m`;
}
function fmtPct(v, digits = 1) {
  return isNum(v) ? `${(v * 100).toFixed(digits)}%` : '—';
}
function fmtSci(v) {
  if (!isNum(v) || v < 0) return '—';
  return v === 0 ? '0' : v.toExponential(1);
}
function fmtAxis(v) {
  const abs = Math.abs(v);
  if (abs >= 1e9) return `${(v / 1e9).toFixed(1)}B`;
  if (abs >= 1e6) return `${(v / 1e6).toFixed(1)}M`;
  if (abs >= 1e4) return `${(v / 1e3).toFixed(0)}k`;
  if (abs >= 100) return v.toFixed(0);
  if (abs >= 10) return v.toFixed(1);
  if (abs >= 1) return v.toFixed(2);
  if (abs >= 0.01) return v.toFixed(3);
  return v.toPrecision(2);
}

/* nvidia-smi reports MiB; some backends report GiB. Normalize to GiB. */
function gpuTotalGb(gpu) {
  if (!gpu || !isNum(gpu.mem_total)) return null;
  return gpu.mem_total > 1000 ? gpu.mem_total / 1024 : gpu.mem_total;
}
function gpuUsedGb(gpu) {
  if (!gpu || !isNum(gpu.mem_used)) return null;
  // Use the total's unit for both values. nvidia-smi reports MiB even when a
  // small used value (for example 460 MiB) looks like it is already in GiB.
  return isNum(gpu.mem_total) && gpu.mem_total > 1000 ? gpu.mem_used / 1024 : gpu.mem_used;
}
function timeAgo(value) {
  if (!value) return '—';
  const d = new Date(value);
  if (Number.isNaN(d.getTime())) return String(value);
  const diff = (Date.now() - d.getTime()) / 1000;
  if (diff < 60) return 'just now';
  if (diff < 3600) return `${Math.floor(diff / 60)}m ago`;
  if (diff < 86400) return `${Math.floor(diff / 3600)}h ago`;
  return d.toLocaleDateString(undefined, { month: 'short', day: 'numeric' });
}
function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

/* ---------------- API ---------------- */

async function api(path, options = {}) {
  const opts = { method: 'GET', ...options };
  const headers = { 'X-TrainWebsite': '1', ...(opts.headers || {}) };
  if (opts.body !== undefined && !(opts.body instanceof FormData)) {
    headers['Content-Type'] = 'application/json';
    opts.body = JSON.stringify(opts.body);
  }
  const res = await fetch(`/api${path}`, { ...opts, headers, cache: 'no-store' });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      if (body && body.detail) detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* plain text error */
    }
    const err = new Error(detail);
    err.status = res.status;
    throw err;
  }
  if (res.status === 204) return {};
  const text = await res.text();
  return text ? JSON.parse(text) : {};
}

/* ---------------- toasts & modal ---------------- */

// A background poll can fail every second; warn once per run and channel so a
// transient error is visible without flooding the toast area (TW-32).
const warnedOnce = new Set();
function warnOnce(key, message) {
  if (warnedOnce.has(key)) return;
  warnedOnce.add(key);
  toast(message, 'warn', 6000);
}

function toast(message, type = 'ok', ms = 4200) {
  const node = el('div', { class: `toast ${type}`, text: message });
  $('#toasts').append(node);
  setTimeout(() => {
    node.style.opacity = '0';
    node.style.transform = 'translateY(4px)';
    node.style.transition = 'opacity .2s, transform .2s';
    setTimeout(() => node.remove(), 220);
  }, ms);
}

let modalResolve = null;
let modalRestoreFocus = null;

function openModal({ title, body, confirmLabel = 'Confirm', danger = true }) {
  const modal = $('#modal');
  $('#modal-title').textContent = title;
  const bodyNode = $('#modal-body');
  if (body instanceof Node) bodyNode.replaceChildren(body);
  else bodyNode.textContent = body || '';
  const confirm = $('#modal-confirm');
  confirm.textContent = confirmLabel;
  confirm.className = `btn ${danger ? 'danger' : 'primary'}`;
  modalRestoreFocus = document.activeElement;
  modal.hidden = false;
  $('#modal-cancel').focus();
  return new Promise((resolve) => {
    modalResolve = resolve;
  });
}

function closeModal(result) {
  const modal = $('#modal');
  if (modal.hidden) return;
  modal.hidden = true;
  if (modalRestoreFocus && typeof modalRestoreFocus.focus === 'function') modalRestoreFocus.focus();
  modalRestoreFocus = null;
  const resolve = modalResolve;
  modalResolve = null;
  if (resolve) resolve(result);
}

function confirmDialog(opts) {
  return openModal({ danger: true, ...opts });
}

function bindModal() {
  $('#modal-cancel').addEventListener('click', () => closeModal(false));
  $('#modal-confirm').addEventListener('click', () => closeModal(true));
  $('#modal').addEventListener('click', (event) => {
    if (event.target instanceof HTMLElement && event.target.dataset.close) closeModal(false);
  });
  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && !$('#modal').hidden) closeModal(false);
  });
}

/* ---------------- charts ---------------- */

const chartConfigs = new WeakMap();

function withAlpha(hex, alpha) {
  const h = hex.replace('#', '');
  const n = parseInt(h, 16);
  const r = (n >> 16) & 255;
  const g = (n >> 8) & 255;
  const b = n & 255;
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

function makeScale(values, log = false, count = 5, format = null) {
  let vals = values.filter(isNum);
  if (log) vals = vals.filter((v) => v > 0);
  if (!vals.length) return null;
  let min = Math.min(...vals);
  let max = Math.max(...vals);
  if (log) {
    min = Math.log10(min);
    max = Math.log10(max);
  }
  if (min === max) {
    const d = Math.abs(min) || 1;
    min -= d * 0.1;
    max += d * 0.1;
  }
  const pad = (max - min) * 0.07;
  min -= pad;
  max += pad;
  let ticks = [];
  if (log) {
    const a = Math.ceil(min);
    const b = Math.floor(max);
    for (let e = a; e <= b; e += 1) ticks.push(e);
    if (ticks.length < 2) {
      const mid = (min + max) / 2;
      ticks = [Math.floor(mid), Math.ceil(mid)];
    }
  } else {
    const span = max - min;
    const step0 = span / Math.max(2, count);
    const mag = 10 ** Math.floor(Math.log10(step0 || 1));
    const norm = step0 / mag;
    let step = mag;
    if (norm > 1 && norm <= 2) step = 2 * mag;
    else if (norm > 2 && norm <= 5) step = 5 * mag;
    else if (norm > 5) step = 10 * mag;
    min = Math.floor(min / step) * step;
    max = Math.ceil(max / step) * step;
    for (let v = min; v <= max + step * 0.5; v += step) ticks.push(+v.toFixed(10));
  }
  return {
    min,
    max,
    ticks,
    log,
    pos(v) {
      const x = log ? Math.log10(Math.max(v, 1e-12)) : v;
      return (x - min) / (max - min || 1);
    },
    label(v) {
      if (format) return format(v);
      return log ? fmtAxis(10 ** v) : fmtAxis(v);
    },
  };
}

function setChart(canvas, series, opts = {}) {
  if (!canvas) return;
  chartConfigs.set(canvas, { series, opts });
  drawChart(canvas);
}

function drawChart(canvas, hoverX = null) {
  const cfg = chartConfigs.get(canvas);
  if (!cfg) return;
  const rect = canvas.getBoundingClientRect();
  if (rect.width < 8 || rect.height < 8) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const W = Math.floor(rect.width);
  const H = Math.floor(rect.height);
  canvas.width = Math.round(W * dpr);
  canvas.height = Math.round(H * dpr);
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);

  const style = getComputedStyle(document.documentElement);
  const muted = style.getPropertyValue('--muted').trim() || '#8b97a6';
  const dim = style.getPropertyValue('--dim').trim() || '#5d6875';
  const border = 'rgba(255,255,255,0.055)';

  const pad = { l: 50, r: cfg.series.some((s) => s.axis === 'right') ? 48 : 14, t: 12, b: 24 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;
  if (pw < 20 || ph < 20) return;

  const points = cfg.series.flatMap((s) => s.points || []).filter((p) => isNum(p[0]) && isNum(p[1]));
  if (!points.length) {
    ctx.fillStyle = dim;
    ctx.font = '11px ui-monospace, Consolas, monospace';
    ctx.textAlign = 'center';
    ctx.fillText('No data yet', W / 2, H / 2);
    return;
  }

  const xVals = points.map((p) => p[0]);
  let xMin = Math.min(...xVals);
  let xMax = Math.max(...xVals);
  if (xMin === xMax) {
    xMin -= 1;
    xMax += 1;
  }
  const leftVals = [];
  const rightVals = [];
  for (const s of cfg.series) {
    for (const p of s.points || []) {
      if (!isNum(p[1])) continue;
      (s.axis === 'right' ? rightVals : leftVals).push(p[1]);
    }
  }
  const yFormat = cfg.opts.yFormat === 'percent' ? (v) => `${(v * 100).toFixed(0)}%` : null;
  const left = makeScale(leftVals, Boolean(cfg.opts.logY), 5, yFormat);
  const right = makeScale(rightVals, false);
  if (!left) return;

  const xPos = (v) => pad.l + ((v - xMin) / (xMax - xMin || 1)) * pw;
  const yPos = (scale, v) => pad.t + (1 - clamp(scale.pos(v), 0, 1)) * ph;

  ctx.lineWidth = 1;
  ctx.font = '10px ui-monospace, Consolas, monospace';
  ctx.textBaseline = 'middle';

  left.ticks.forEach((tick) => {
    if (tick < left.min || tick > left.max) return;
    const y = yPos(left, left.log ? 10 ** tick : tick);
    if (y < pad.t - 1 || y > pad.t + ph + 1) return;
    ctx.strokeStyle = border;
    ctx.beginPath();
    ctx.moveTo(pad.l, y + 0.5);
    ctx.lineTo(pad.l + pw, y + 0.5);
    ctx.stroke();
    ctx.fillStyle = dim;
    ctx.textAlign = 'right';
    ctx.fillText(left.label(tick), pad.l - 7, y);
  });

  if (right) {
    ctx.textAlign = 'left';
    right.ticks.forEach((tick) => {
      if (tick < right.min || tick > right.max) return;
      const y = yPos(right, tick);
      if (y < pad.t - 1 || y > pad.t + ph + 1) return;
      ctx.fillStyle = dim;
      ctx.fillText(right.label(tick), pad.l + pw + 7, y);
    });
  }

  const xTicks = 5;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  for (let i = 0; i <= xTicks; i += 1) {
    const v = xMin + ((xMax - xMin) * i) / xTicks;
    const x = xPos(v);
    ctx.fillStyle = dim;
    const xLabel = xMax > 1e11 ? new Date(v).toLocaleTimeString([], { hour12: false, minute: '2-digit', second: '2-digit' }) : fmtAxis(v);
    ctx.fillText(xLabel, x, pad.t + ph + 7);
    ctx.strokeStyle = 'rgba(255,255,255,0.035)';
    ctx.beginPath();
    ctx.moveTo(x + 0.5, pad.t);
    ctx.lineTo(x + 0.5, pad.t + ph);
    ctx.stroke();
  }

  for (const s of cfg.series) {
    const pts = (s.points || []).filter((p) => isNum(p[0]) && isNum(p[1]));
    if (!pts.length) continue;
    const scale = s.axis === 'right' ? right : left;
    if (!scale) continue;
    if (s.fill && pts.length > 1) {
      ctx.beginPath();
      pts.forEach((p, i) => {
        const x = xPos(p[0]);
        const y = yPos(scale, p[1]);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.lineTo(xPos(pts[pts.length - 1][0]), pad.t + ph);
      ctx.lineTo(xPos(pts[0][0]), pad.t + ph);
      ctx.closePath();
      const grad = ctx.createLinearGradient(0, pad.t, 0, pad.t + ph);
      grad.addColorStop(0, withAlpha(s.color, 0.16));
      grad.addColorStop(1, withAlpha(s.color, 0));
      ctx.fillStyle = grad;
      ctx.fill();
    }
    ctx.beginPath();
    ctx.strokeStyle = s.color;
    ctx.lineWidth = s.width || 1.7;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    if (s.dash) ctx.setLineDash([4, 3]);
    else ctx.setLineDash([]);
    pts.forEach((p, i) => {
      const x = xPos(p[0]);
      const y = yPos(scale, p[1]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.setLineDash([]);

    if (s.dots && pts.length <= 80) {
      ctx.fillStyle = s.color;
      for (const p of pts) {
        ctx.beginPath();
        ctx.arc(xPos(p[0]), yPos(scale, p[1]), 2.2, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }

  cfg._geom = { pad, pw, ph, xMin, xMax, left, right, xPos, yPos };

  if (isNum(hoverX)) {
    const x = clamp(xPos(hoverX), pad.l, pad.l + pw);
    ctx.strokeStyle = 'rgba(255,255,255,0.22)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x + 0.5, pad.t);
    ctx.lineTo(x + 0.5, pad.t + ph);
    ctx.stroke();
    for (const s of cfg.series) {
      const pts = s.points || [];
      let best = null;
      for (const p of pts) {
        if (!isNum(p[0]) || !isNum(p[1])) continue;
        if (!best || Math.abs(p[0] - hoverX) < Math.abs(best[0] - hoverX)) best = p;
      }
      if (!best) continue;
      const scale = s.axis === 'right' ? right : left;
      if (!scale) continue;
      ctx.fillStyle = '#0a0d10';
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(xPos(best[0]), yPos(scale, best[1]), 3.1, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
  }
}

function renderLegend(container, series) {
  const node = typeof container === 'string' ? $(container) : container;
  if (!node) return;
  clear(node);
  for (const s of series) {
    node.append(
      el('span', { class: 'legend-item' },
        el('span', { class: `swatch${s.dash ? ' dash' : ''}`, style: `background:${s.color};border-color:${s.color}` }),
        s.label,
      ),
    );
  }
}

function showChartTip(canvas, xVal, clientX) {
  const wrap = canvas.closest('.chart-wrap');
  const tip = wrap ? $('.chart-tip', wrap) : null;
  const cfg = chartConfigs.get(canvas);
  if (!tip || !cfg || !cfg._geom) return;
  const { xPos, left, right } = cfg._geom;
  const rows = [];
  for (const s of cfg.series) {
    const pts = (s.points || []).filter((p) => isNum(p[0]) && isNum(p[1]));
    if (!pts.length) continue;
    let best = pts[0];
    for (const p of pts) if (Math.abs(p[0] - xVal) < Math.abs(best[0] - xVal)) best = p;
    rows.push({ label: s.label, color: s.color, value: best[1] });
  }
  if (!rows.length) return;
  clear(tip);
  const timeAxis = cfg._geom.xMax > 1e11;
  tip.append(el('div', { class: 'tip-k', text: timeAxis ? new Date(xVal).toLocaleTimeString([], { hour12: false }) : `step ${fmtInt(xVal)}` }));
  for (const row of rows) {
    tip.append(el('div', {},
      el('span', { style: `color:${row.color}`, text: '■ ' }),
      `${row.label}: `,
      el('b', { text: fmtNum(row.value, row.value < 10 ? 4 : 2) }),
    ));
  }
  tip.hidden = false;
  const wrapRect = wrap.getBoundingClientRect();
  const relX = clamp(clientX - wrapRect.left + 14, 6, Math.max(6, wrapRect.width - tip.offsetWidth - 6));
  tip.style.left = `${relX}px`;
  tip.style.top = '8px';
  void xPos;
}

function hideChartTip(canvas) {
  const wrap = canvas.closest('.chart-wrap');
  const tip = wrap ? $('.chart-tip', wrap) : null;
  if (tip) tip.hidden = true;
}

function initChartHover() {
  $$('canvas[data-chart]').forEach((canvas) => {
    if (canvas.dataset.hoverBound) return;
    canvas.dataset.hoverBound = '1';
    canvas.addEventListener('mousemove', (event) => {
      const cfg = chartConfigs.get(canvas);
      if (!cfg || !cfg._geom) return;
      const rect = canvas.getBoundingClientRect();
      const { pad, pw, xMin, xMax } = cfg._geom;
      const px = event.clientX - rect.left;
      if (px < pad.l || px > pad.l + pw) {
        hideChartTip(canvas);
        drawChart(canvas);
        return;
      }
      const xVal = xMin + ((px - pad.l) / pw) * (xMax - xMin);
      drawChart(canvas, xVal);
      showChartTip(canvas, xVal, event.clientX);
    });
    canvas.addEventListener('mouseleave', () => {
      hideChartTip(canvas);
      drawChart(canvas);
    });
  });
}

function redrawCharts() {
  $$('canvas[data-chart]').forEach((canvas) => drawChart(canvas));
}

function ema(points, alpha) {
  if (!alpha) return points;
  let prev = null;
  return points.map(([x, y]) => {
    prev = prev === null ? y : alpha * prev + (1 - alpha) * y;
    return [x, prev];
  });
}

function decimate(points, max = 1400) {
  if (points.length <= max) return points;
  const stride = Math.ceil(points.length / max);
  const out = [];
  for (let i = 0; i < points.length; i += stride) out.push(points[i]);
  if (out[out.length - 1] !== points[points.length - 1]) out.push(points[points.length - 1]);
  return out;
}

/* ---------------- routing ---------------- */

function applyRoute() {
  const raw = (location.hash || '#overview').replace(/^#\/?/, '');
  const view = VIEWS.includes(raw) ? raw : 'overview';
  S.view = view;
  for (const name of VIEWS) {
    const section = $(`#view-${name}`);
    if (section) section.hidden = name !== view;
  }
  $$('.nav-item').forEach((btn) => {
    const active = btn.dataset.view === view;
    btn.classList.toggle('active', active);
    if (active) btn.setAttribute('aria-current', 'page');
    else btn.removeAttribute('aria-current');
  });
  setText('#page-title', TITLES[view]);
  if (view === 'overview') renderOverview();
  if (view === 'new') {
    renderNewRun();
    void loadModels();
  }
  if (view === 'datasets') {
    loadInstalledDatasets();
    loadDatasetJobs();
    maybeSeedDatasetSearch();
  }
  if (view === 'runs') loadRuns();
  if (view === 'export') loadExportRuns();
  if (view === 'doctor') loadDoctor();
  requestAnimationFrame(redrawCharts);
}

function go(view) {
  location.hash = view;
}

/* ---------------- global state ---------------- */

function activeRun() {
  return S.runs.find((r) => ACTIVE_STATES.has(r.state)) || null;
}

function isRunActive() {
  return Boolean(activeRun());
}

function currentSummary() {
  if (!S.run) return null;
  return S.run.summary || null;
}

function latestMetric(type) {
  for (let i = S.metrics.length - 1; i >= 0; i -= 1) {
    if (S.metrics[i].type === type) return S.metrics[i];
  }
  return null;
}

function metricPoints(type, field, smooth = 0) {
  const pts = S.metrics
    .filter((m) => m.type === type && isNum(m[field]) && isNum(m.step))
    .map((m) => [m.step, m[field]]);
  return decimate(ema(pts, smooth));
}

function ingestMetric(metric) {
  if (!metric || !metric.type) return;
  const key = `${metric.type}:${metric.step}:${metric.eval_loss ?? ''}`;
  if (S.metrics.some((m) => `${m.type}:${m.step}:${m.eval_loss ?? ''}` === key)) return;
  S.metrics.push(metric);
  S.metrics.sort((a, b) => (a.step || 0) - (b.step || 0));
}

function updateRunSummaryFromMetrics() {
  const step = latestMetric('step');
  const evalM = latestMetric('eval');
  if (!S.run || !S.run.summary) return;
  const sum = S.run.summary;
  if (step) {
    if (isNum(step.step)) sum.step = step.step;
    if (isNum(step.loss)) sum.loss = step.loss;
    if (isNum(step.lr)) sum.lr = step.lr;
    if (isNum(step.tok_s)) sum.tok_s = step.tok_s;
    if (isNum(step.elapsed)) sum.elapsed = step.elapsed;
    if (isNum(step.eta)) sum.eta = step.eta;
    if (isNum(step.vram_alloc_gb)) sum.vram_gb = step.vram_alloc_gb;
    if (isNum(step.token_acc)) sum.token_acc = step.token_acc;
  }
  if (evalM) {
    if (isNum(evalM.eval_loss)) sum.eval_loss = evalM.eval_loss;
    if (isNum(evalM.ppl)) sum.ppl = evalM.ppl;
    if (isNum(evalM.token_acc)) sum.token_acc = evalM.token_acc;
  }
}

/* ---------------- health / gpu / runs polling ---------------- */

async function loadHealth() {
  try {
    const health = await api('/health');
    S.health = health;
    const pill = $('#pill-server');
    pill.className = `pill ${health.ok ? 'ok' : 'bad'}`;
    if (pill.lastChild && pill.lastChild.nodeType === 3) pill.lastChild.textContent = health.cuda ? ' CUDA' : ' server';
    pill.title = health.cuda ? `CUDA ready · ${health.gpu || ''}` : 'CUDA not available';
  } catch {
    const pill = $('#pill-server');
    pill.className = 'pill bad';
    if (pill.lastChild && pill.lastChild.nodeType === 3) pill.lastChild.textContent = ' offline';
    pill.title = 'The Trainer server is not responding.';
  }
}

async function loadGpu() {
  try {
    const gpu = await api('/gpu');
    S.gpu = gpu;
    S.gpuHistory.push({ ts: Date.now(), ...gpu });
    if (S.gpuHistory.length > 360) S.gpuHistory.splice(0, S.gpuHistory.length - 360);
    const pill = $('#pill-gpu');
    if (isNum(gpu.mem_used) && isNum(gpu.mem_total)) {
      pill.className = 'pill ok';
      if (pill.lastChild && pill.lastChild.nodeType === 3) pill.lastChild.textContent = ` GPU ${Math.round((gpu.mem_used / gpu.mem_total) * 100)}%`;
      pill.title = `${gpu.name || 'GPU'} · ${fmtNum(gpuUsedGb(gpu), 1)} / ${fmtNum(gpuTotalGb(gpu), 1)} GB`;
    } else {
      pill.className = 'pill warn';
      if (pill.lastChild && pill.lastChild.nodeType === 3) pill.lastChild.textContent = ' GPU n/a';
    }
    setText('#gpu-name', gpu.name || '—');
    renderGpuChart();
    updateGpuTiles();
  } catch {
    const pill = $('#pill-gpu');
    pill.className = 'pill warn';
    if (pill.lastChild && pill.lastChild.nodeType === 3) pill.lastChild.textContent = ' GPU n/a';
  }
}

function renderGpuChart() {
  const canvas = $('#chart-gpu');
  if (!canvas) return;
  const hist = S.gpuHistory;
  const util = decimate(hist.filter((g) => isNum(g.util)).map((g) => [g.ts, g.util]), 600);
  const temp = decimate(hist.filter((g) => isNum(g.temp)).map((g) => [g.ts, g.temp]), 600);
  const vram = decimate(hist.filter((g) => isNum(g.mem_used) && isNum(g.mem_total)).map((g) => [g.ts, gpuUsedGb(g)]), 600);
  const series = [
    { key: 'util', label: 'GPU util %', color: PALETTE.blue, points: util, fill: true },
    { key: 'temp', label: 'temp °C', color: PALETTE.red, points: temp },
    { key: 'vram', label: 'VRAM GB', color: PALETTE.purple, points: vram, axis: 'right' },
  ];
  renderLegend('#legend-gpu', series);
  setChart(canvas, series, {});
}

function updateGpuTiles() {
  if (!S.gpu) return;
  const step = latestMetric('step');
  if (isNum(S.gpu.util)) setText('#tile-gpu', `${Math.round(S.gpu.util)}%`);
  if (isNum(S.gpu.mem_used)) setText('#tile-vram', `${fmtNum(gpuUsedGb(S.gpu), 1)} GB`);
  if (step && isNum(step.vram_alloc_gb)) {
    setText('#tile-vram', `${step.vram_alloc_gb.toFixed(1)} GB`);
    setText('#tile-vram-s', 'allocated by torch');
  }
  if (isNum(S.gpu.temp)) setText('#tile-gpu-s', `${S.gpu.temp}°C · ${isNum(S.gpu.power) ? Math.round(S.gpu.power) + 'W' : '—'}`);
}

async function loadRuns() {
  const previouslyActive = new Set(
    S.runs.filter((r) => ACTIVE_STATES.has(r.state)).map((r) => r.id)
  );
  try {
    const data = await api('/runs');
    S.runs = Array.isArray(data.items) ? data.items : [];
    const ended = [...previouslyActive].some((id) => {
      const run = S.runs.find((r) => r.id === id);
      return !run || !ACTIVE_STATES.has(run.state);
    });
    if (ended || (S.view === 'new' && activeRun())) void loadModels();
    renderRunsTable();
    renderSidebarRun();
    updateStartAvailability();
    const doctorBtn = $('#doctor-run');
    if (doctorBtn && doctorBtn.dataset.blocked === '1' && !activeRun()) {
      doctorBtn.dataset.blocked = '';
      doctorBtn.disabled = false;
      doctorBtn.title = '';
    }
    if (S.view === 'overview') {
      if (!S.runId) {
        const candidate = activeRun() || S.runs[0];
        if (candidate) openRun(candidate.id, { silent: true });
        else renderOverview();
      } else {
        const summary = S.runs.find((r) => r.id === S.runId);
        if (summary && S.run) {
          S.run.summary = { ...S.run.summary, ...summary };
          renderOverview();
        }
      }
    }
  } catch (err) {
    if (S.view === 'runs') {
      $('#runs-body').replaceChildren(el('tr', {}, el('td', { colspan: 10 }, el('div', { class: 'empty small', text: err.message }))));
    }
  }
}

function renderSidebarRun() {
  const run = currentSummary();
  setText('#sidebar-run', run ? `${run.name || run.id} · ${run.state}` : isRunActive() ? `${activeRun().name} · ${activeRun().state}` : 'No active run');
}

/* ---------------- overview ---------------- */

async function openRun(id, { silent = false } = {}) {
  if (!id) return;
  S.runId = id;
  S.logText = '';
  S.logOffset = 0;
  warnedOnce.clear();
  try {
    const run = await api(`/runs/${encodeURIComponent(id)}`);
    S.run = run;
    S.metrics = [];
    renderOverview();
    renderSidebarRun();
    await Promise.allSettled([loadMetrics(id, 0), loadLog(id, 0)]);
    connectRunEvents(id);
    if (!silent) go('overview');
  } catch (err) {
    S.run = null;
    renderOverview(err.message);
    if (!silent) toast(`Could not open run: ${err.message}`, 'bad');
  }
}

async function loadMetrics(id, since = 0) {
  try {
    const data = await api(`/runs/${encodeURIComponent(id)}/metrics?since=${encodeURIComponent(since)}`);
    // TW-11: the byte offset this response read up to, so the live stream does
    // not replay it and does not skip what was written in between.
    if (isNum(data.offset)) S.metricsOffset = data.offset;
    const items = Array.isArray(data.items) ? data.items : [];
    for (const metric of items) ingestMetric(metric);
    updateRunSummaryFromMetrics();
    if (S.view === 'overview') renderOverview();
  } catch (err) {
    warnOnce(`metrics:${id}`, `Metrics paused: ${err.message}`);
  }
}

async function loadLog(id, offset = 0) {
  try {
    const data = await api(`/runs/${encodeURIComponent(id)}/log?offset=${encodeURIComponent(offset)}`);
    if (data && typeof data.text === 'string' && data.text.length) {
      S.logText += data.text;
      if (S.logText.length > 600000) S.logText = S.logText.slice(-500000);
      S.logOffset = isNum(data.offset) ? data.offset : S.logOffset + data.text.length;
    } else if (isNum(data.offset)) {
      S.logOffset = data.offset;
    }
    renderLog();
  } catch (err) {
    warnOnce(`log:${id}`, `Log paused: ${err.message}`);
  }
}

function connectRunEvents(id) {
  if (S.sse) {
    S.sse.close();
    S.sse = null;
  }
  if (typeof EventSource === 'undefined') return;
  try {
    // TW-11: hand the page's own offsets to the stream. Without them the server
    // starts at the current end, and bytes written while the page was loading
    // are lost.
    const metricsOffset = isNum(S.metricsOffset) ? S.metricsOffset : 0;
    const logOffset = isNum(S.logOffset) ? S.logOffset : 0;
    const es = new EventSource(
      `/api/runs/${encodeURIComponent(id)}/events?metrics_offset=${encodeURIComponent(metricsOffset)}&log_offset=${encodeURIComponent(logOffset)}`,
    );
    S.sse = es;
    const parse = (event) => {
      try {
        return JSON.parse(event.data);
      } catch {
        return null;
      }
    };
    es.addEventListener('metrics', (event) => {
      const metric = parse(event);
      if (metric) {
        ingestMetric(metric);
        updateRunSummaryFromMetrics();
        if (S.view === 'overview') renderOverview();
      }
    });
    es.addEventListener('log', (event) => {
      const data = parse(event);
      if (data && typeof data.text === 'string') {
        S.logText += data.text;
        if (isNum(data.offset)) S.logOffset = data.offset;
        renderLog();
      }
    });
    es.addEventListener('status', (event) => {
      const data = parse(event);
      if (data && S.run) {
        if (!S.run.status) S.run.status = {};
        S.run.status.state = data.state || S.run.status.state;
        if (data.message) S.run.status.message = data.message;
        renderOverview();
      }
    });
    es.addEventListener('gpu', (event) => {
      const data = parse(event);
      if (data) {
        S.gpu = data;
        S.gpuHistory.push({ ts: Date.now(), ...data });
        renderGpuChart();
        updateGpuTiles();
      }
    });
    es.onerror = () => {
      es.close();
      if (S.sse === es) S.sse = null;
      // Polling keeps running as the fallback, but the user should know the
      // live stream dropped instead of silently seeing stale numbers.
      warnOnce(`sse:${id}`, 'Live stream lost; polling continues.');
    };
  } catch (err) {
    S.sse = null;
    warnOnce(`sse:${id}`, `Live stream unavailable: ${err.message}`);
  }
}

function renderOverview(errorMessage = null) {
  const content = $('#ov-content');
  const empty = $('#ov-empty');
  const summary = currentSummary();
  if (!S.runId || !S.run || !summary) {
    content.hidden = true;
    empty.hidden = false;
    if (errorMessage) {
      const p = empty.querySelector('p');
      if (p) p.textContent = errorMessage;
    }
    setText('#sidebar-run', isRunActive() ? `${activeRun().name} · ${activeRun().state}` : 'No active run');
    return;
  }
  empty.hidden = true;
  content.hidden = false;

  const status = S.run.status || {};
  const state = status.state || summary.state || 'unknown';
  const config = S.run.config || {};
  const step = latestMetric('step');
  const evalM = latestMetric('eval');

  setText('#ov-run-name', summary.name || summary.id || '—');
  setText('#ov-model', summary.model || config.model || '—');
  setText('#ov-dataset', summary.dataset_id || config.dataset_id || '—');
  const badge = $('#ov-state');
  badge.textContent = state;
  badge.className = `badge ${RUN_STATE_CLASS[state] || 'neutral'}`;

  const maxSteps = summary.max_steps || config.max_steps || 0;
  const currentStep = summary.step || step?.step || 0;
  setText('#ov-step', fmtInt(currentStep));
  setText('#ov-maxstep', fmtInt(maxSteps));
  setText('#ov-elapsed', fmtDur(summary.elapsed || step?.elapsed));
  setText('#ov-eta', summary.eta !== undefined ? fmtDur(summary.eta) : step?.eta !== undefined ? fmtDur(step.eta) : '—');
  const pct = maxSteps > 0 ? clamp((currentStep / maxSteps) * 100, 0, 100) : 0;
  $('#ov-progress-fill').style.width = `${pct}%`;
  const progress = $('#ov-progress');
  progress.setAttribute('aria-valuenow', String(Math.round(pct)));
  progress.setAttribute('aria-valuemax', '100');

  const bits = [];
  if (config.seq_len) bits.push(`${fmtInt(config.seq_len)} ctx`);
  if (config.grad_accum) bits.push(`accum ${config.grad_accum}`);
  if (config.lr) bits.push(`lr ${fmtSci(config.lr)}`);
  if (config.lora_r) bits.push(`LoRA r${config.lora_r}`);
  if (config.packing !== undefined) bits.push(config.packing ? 'packed' : 'unpacked');
  if (config.train_mode) bits.push(`${config.train_mode} graph`);
  if (status.message) bits.push(status.message);
  setText('#ov-sub', bits.join(' · ') || '—');
  const runUsage = S.run.usage || {};
  const modelUsage = S.run.model_usage || runUsage;
  const totalTokens = isNum(modelUsage.tokens) ? modelUsage.tokens : 0;
  const runTokens = isNum(runUsage.tokens) ? runUsage.tokens : 0;
  const totalRuns = isNum(modelUsage.runs) ? modelUsage.runs : 0;
  const usageText = totalTokens > 0 || runTokens > 0
    ? `Model total ${fmtCompact(totalTokens)} tokens · ${fmtInt(totalRuns)} run${totalRuns === 1 ? '' : 's'} · this run ${fmtCompact(runTokens)}`
    : 'No training tokens yet';
  setText('#ov-usage', usageText);
  const usageNode = $('#ov-usage');
  if (usageNode) {
    usageNode.title = `Exact: ${fmtInt(totalTokens)} tokens across ${fmtInt(totalRuns)} run${totalRuns === 1 ? '' : 's'} on this model; this run ${fmtInt(runTokens)}.`;
  }

  const loss = evalM && isNum(evalM.eval_loss) ? evalM.eval_loss : summary.loss ?? step?.loss;
  const trainLoss = step?.loss ?? summary.loss;
  setText('#tile-loss', fmtNum(trainLoss, 4));
  setText('#tile-loss-s', step ? `step ${fmtInt(step.step)}` : 'train');
  const bestEval = isNum(summary.best_eval) ? summary.best_eval : (evalM?.eval_loss ?? summary.eval_loss);
  const bestStep = isNum(summary.best_step) ? summary.best_step : evalM?.step;
  setText('#tile-eval', fmtNum(evalM?.eval_loss ?? summary.eval_loss, 4));
  const evalSub = evalM
    ? `last ${fmtInt(evalM.step)}${isNum(bestEval) ? ` · best ${fmtNum(bestEval, 4)} @ ${fmtInt(bestStep)}` : ''}`
    : 'held-out';
  setText('#tile-eval-s', evalSub);
  const evalSubNode = $('#tile-eval-s');
  if (evalSubNode) {
    evalSubNode.title = isNum(bestEval) && isNum(bestStep)
      ? `Best held-out loss ${fmtNum(bestEval, 5)} at step ${fmtInt(bestStep)} · lower is better`
      : '';
  }
  const ppl = evalM?.ppl ?? summary.ppl ?? (isNum(loss) && loss < 40 ? Math.exp(loss) : null);
  setText('#tile-ppl', isNum(ppl) ? (ppl > 1e9 ? ppl.toExponential(2) : fmtNum(ppl, 1)) : '—');
  const acc = evalM?.token_acc ?? summary.token_acc ?? step?.token_acc;
  setText('#tile-acc', fmtPct(acc, 2));
  setText('#tile-lr', fmtSci(step?.lr ?? summary.lr));
  setText('#tile-toks', isNum(step?.tok_s) ? fmtCompact(step.tok_s) : isNum(summary.tok_s) ? fmtCompact(summary.tok_s) : '—');
  const vram = step?.vram_alloc_gb ?? summary.vram_gb;
  setText('#tile-vram', isNum(vram) ? `${vram.toFixed(1)} GB` : '—');
  setText('#tile-vram-s', isNum(vram) ? 'allocated by torch' : 'allocated');
  updateGpuTiles();

  const stop = $('#ov-stop');
  const canStop = ACTIVE_STATES.has(state) && state !== 'stopping';
  stop.disabled = !canStop;
  stop.textContent = state === 'stopping' ? 'Stopping…' : 'Stop run';

  const smooth = parseFloat($('#loss-smooth').value) || 0;
  const logY = $('#loss-log').checked;
  const trainPts = decimate(ema(metricPoints('step', 'loss'), smooth));
  const evalPts = metricPoints('eval', 'eval_loss');
  setChart($('#chart-loss'), [
    { key: 'train', label: 'train', color: PALETTE.blue, points: trainPts, fill: true },
    { key: 'eval', label: 'eval', color: PALETTE.amber, points: evalPts, dash: true, dots: true },
  ], { logY });
  renderLegend('#legend-loss', [
    { label: smooth ? `train · EMA ${smooth}` : 'train', color: PALETTE.blue },
    { label: 'eval', color: PALETTE.amber, dash: true },
  ]);

  const accSmooth = parseFloat($('#acc-smooth').value) || 0;
  const accTrain = decimate(ema(metricPoints('step', 'token_acc'), accSmooth));
  const accEval = metricPoints('eval', 'token_acc');
  setChart($('#chart-acc'), [
    { key: 'train', label: 'train acc', color: PALETTE.teal, points: accTrain, fill: true },
    { key: 'eval', label: 'eval acc', color: PALETTE.amber, points: accEval, dash: true, dots: true },
  ], { yFormat: 'percent' });
  renderLegend('#legend-acc', [
    { label: 'train', color: PALETTE.teal },
    { label: 'eval', color: PALETTE.amber, dash: true },
  ]);

  const lrPts = metricPoints('step', 'lr');
  const gradPts = metricPoints('step', 'grad_norm');
  setChart($('#chart-lr'), [
    { key: 'lr', label: 'learning rate', color: PALETTE.purple, points: lrPts },
    { key: 'grad', label: 'grad norm', color: PALETTE.pink, points: gradPts, axis: 'right' },
  ], {});
  renderLegend('#legend-lr', [
    { label: 'learning rate', color: PALETTE.purple },
    { label: 'grad norm', color: PALETTE.pink },
  ]);

  renderGpuChart();
  renderLog();
  renderSidebarRun();
  initChartHover();
  requestAnimationFrame(redrawCharts);
}

/* ---------------- log ---------------- */

function renderLog() {
  const pre = $('#log-view');
  if (!pre) return;
  const filter = ($('#log-filter').value || '').trim().toLowerCase();
  S.logFilter = filter;
  const lines = S.logText.split(/\r?\n/);
  const shown = [];
  for (const line of lines) {
    if (filter && !line.toLowerCase().includes(filter)) continue;
    shown.push(line);
  }
  const slice = shown.slice(-1800);
  const auto = $('#log-autoscroll').checked;
  const atBottom = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 30;
  const frag = document.createDocumentFragment();
  for (const line of slice) {
    const cls = /error|traceback|exception|nan|out of memory|oom/i.test(line)
      ? 'log-line err'
      : /warn|cannot|fallback|skipp/i.test(line)
        ? 'log-line warn'
        : /^step\s|loss=|eval/i.test(line)
          ? 'log-line step'
          : '';
    frag.append(el('span', { class: cls, text: line }), document.createTextNode('\n'));
  }
  pre.replaceChildren(frag);
  setText('#log-sub', `${shown.length} lines${filter ? ` · filter "${filter}"` : ''} · ${fmtBytes(S.logText.length)}`);
  if (auto || atBottom) pre.scrollTop = pre.scrollHeight;
}

/* ---------------- new run ---------------- */

let modelsLoading = false;

async function loadModels() {
  if (modelsLoading) return;
  modelsLoading = true;
  try {
    const data = await api('/models');
    S.models = Array.isArray(data.items) ? data.items : [];
    S.modelsError = null;
    renderModelCards();
    updateStartAvailability();
  } catch (err) {
    S.models = [];
    S.modelsError = err.message;
    renderModelCards();
    updateStartAvailability();
  } finally {
    modelsLoading = false;
  }
}

function renderModelCards() {
  const box = $('#model-cards');
  if (!box) return;
  clear(box);
  if (!S.models.length) {
    box.append(el('div', {
      class: 'empty small',
      text: S.modelsError ? `Trainer API unreachable while loading models: ${S.modelsError}` : 'No exports found under ../exports.',
    }));
    return;
  }
  const current = $('input[name="model"]:checked')?.value;
  const large = S.models.filter((m) => isNum(m.params) && m.params >= 1e9);
  const models = large.length ? large : S.models;
  const preferred = current || models.find((m) => m.id === 'non-moe')?.id || models[0].id;
  for (const model of models) {
    const id = model.id || model.label;
    const stage = model.untrained
      ? (model.training_stage === 'untrained_random_init' ? 'random init' : 'untrained')
      : model.fine_tuned ? 'fine-tuned' : 'trained';
    const usage = model.usage || {};
    const tokens = isNum(usage.tokens) ? usage.tokens : 0;
    const steps = isNum(usage.steps) ? usage.steps : 0;
    const runs = isNum(usage.runs) ? usage.runs : 0;
    const trained = tokens > 0
      ? `Trained ${fmtCompact(tokens)} tokens · ${fmtInt(steps)} steps · ${fmtInt(runs)} run${runs === 1 ? '' : 's'}`
      : 'No training tokens yet';
    const last = usage.last_trained_at ? ` Last trained ${timeAgo(usage.last_trained_at)}.` : '';
    const usageTitle = `Exact: ${fmtInt(tokens)} tokens. Cumulative training tokens across ${fmtInt(runs)} run${runs === 1 ? '' : 's'} on this export.${last}`;
    const card = el('label', { class: `model-card${id === preferred ? ' selected' : ''}` },
      el('input', { type: 'radio', name: 'model', value: id, checked: id === preferred }),
      el('div', {},
        el('div', { class: 'model-name', text: model.label || id }),
        el('div', { class: 'model-meta', text: `${model.sidecars ?? '—'} sidecars · ${fmtInt(model.context)} ctx · ${stage}` }),
        el('div', { class: 'model-usage', text: trained, title: usageTitle }),
      ),
      el('div', { class: 'model-params', text: fmtParams(model.params) }),
    );
    card.addEventListener('change', () => {
      $$('.model-card').forEach((c) => c.classList.remove('selected'));
      card.classList.add('selected');
      updateModelWarning();
      updateEpochEstimate();
      updateStartAvailability();
      updateVramEstimate();
    });
    box.append(card);
  }
  updateModelWarning();
}

function updateModelWarning() {
  const selected = $('input[name="model"]:checked')?.value;
  const model = S.models.find((m) => m.id === selected);
  const warning = $('#model-warning');
  if (!warning) return;
  if (model?.untrained) {
    const reason = model.training_stage === 'untrained_random_init'
      ? 'random initialization at seed 0'
      : 'a development checkpoint that is not trained for quality';
    warning.hidden = false;
    warning.textContent = `This export is ${reason}. It has no language ability yet; QLoRA can prove the pipeline, but a short run cannot turn it into a model that answers new prompts. Use a genuinely pretrained base for text quality.`;
  } else {
    warning.hidden = true;
    warning.textContent = '';
  }
}

function setSelectOptions(select, items, { valueKey = 'value', labelKey = 'label', placeholder = null } = {}) {
  if (!select) return;
  clear(select);
  if (placeholder) select.append(el('option', { value: '', text: placeholder }));
  for (const item of items) {
    select.append(el('option', { value: item[valueKey], text: item[labelKey] }));
  }
}

async function loadDatasetsForRun() {
  try {
    const data = await api('/datasets');
    S.datasets = Array.isArray(data.items) ? data.items : [];
    S.datasetsError = null;
    renderInstalledDatasets();
    renderDatasetSelect();
  } catch (err) {
    S.datasetsError = err.message;
    S.datasets = [];
    renderInstalledDatasets();
    renderDatasetSelect();
  }
}

function renderDatasetSelect() {
  const select = $('#dataset-select');
  const hint = $('#dataset-hint');
  if (!select) return;
  const previous = select.value;
  setSelectOptions(select, S.datasets.map((d) => ({
    value: d.id,
    label: `${d.name || d.repo} · ${fmtCompact(d.rows)} rows · ${fmtBytes(d.bytes)}`,
  })), { placeholder: S.datasets.length ? null : 'No local datasets' });
  if (previous && S.datasets.some((d) => d.id === previous)) select.value = previous;
  select.disabled = S.datasets.length === 0;
  if (hint) {
    hint.replaceChildren();
    if (S.datasets.length) {
      hint.append(`Training reads ${S.datasets.length} local dataset${S.datasets.length === 1 ? '' : 's'} from TrainWebsite/data. `, el('a', { href: '#datasets', text: 'Manage →' }));
    } else if (S.datasetsError) {
      hint.append(`Trainer API unreachable while loading datasets: ${S.datasetsError}`);
    } else {
      hint.append('No datasets yet. ', el('a', { href: '#datasets', text: 'Search Hugging Face →' }));
    }
  }
  updateStartAvailability();
  updateEpochEstimate();
}

const PRESETS = {
  smoke: { max_steps: 100, seq_len: 4096, eval_steps: 25, save_steps: 25, lr: 0.0002, train_mode: 'fast' },
  standard: { max_steps: 1000, seq_len: 4096, eval_steps: 50, save_steps: 50, lr: 0.0002, train_mode: 'fast' },
  custom: {},
};

function applyPreset(name) {
  $$('#preset-buttons .preset').forEach((b) => b.classList.toggle('active', b.dataset.preset === name));
  const preset = PRESETS[name];
  if (!preset) return;
  for (const [key, value] of Object.entries(preset)) {
    const input = $(`#${key}`);
    if (input) input.value = value;
  }
  updateVramEstimate();
  updateContextWarning();
  updateEpochEstimate();
}

function evalRowsFor(total) {
  if (!(total > 0)) return 0;
  const raw = total > 500
    ? Math.max(8, Math.min(2048, Math.floor(total / 50)))
    : Math.max(1, Math.floor(total / 5));
  return Math.min(raw, Math.max(1, total - 1));
}

function budgetFromForm() {
  const datasetId = $('#dataset-select')?.value;
  const dataset = S.datasets.find((d) => d.id === datasetId);
  if (!dataset || !isNum(dataset.estimated_tokens) || !isNum(dataset.rows) || dataset.rows < 2) return null;
  const rows = dataset.rows;
  const evalRows = isNum(dataset.eval_rows) ? dataset.eval_rows : evalRowsFor(rows);
  const trainRows = isNum(dataset.train_rows) ? dataset.train_rows : Math.max(1, rows - evalRows);
  const trainTokens = isNum(dataset.train_tokens)
    ? dataset.train_tokens
    : dataset.estimated_tokens * (trainRows / rows);
  if (!(trainTokens > 0)) return null;
  const seq = Number($('#seq_len')?.value) || 4096;
  const steps = Number($('#max_steps')?.value) || 0;
  const accum = Number($('#grad_accum')?.value) || 8;
  const chat = dataset.format === 'chat';
  const packing = !chat && Boolean($('#packing')?.checked);
  const averageRow = dataset.estimated_tokens / rows;
  // Packing fills each sample to seq_len; unpacked samples are one row each
  // and therefore average less than seq_len.
  const perSample = packing ? seq : Math.min(seq, averageRow);
  const tokensPerStep = Math.max(1, accum) * perSample;
  const tokensSeen = Math.max(0, steps) * tokensPerStep;
  return {
    dataset,
    rows,
    evalRows,
    trainRows,
    trainTokens,
    seq,
    steps,
    accum,
    packing,
    averageRow,
    tokensPerStep,
    tokensSeen,
    epochs: tokensSeen / trainTokens,
  };
}

function updateEpochEstimate() {
  const hint = $('#budget-hint');
  const warning = $('#epoch-warning');
  const budget = budgetFromForm();
  if (!hint) return;
  if (!budget) {
    hint.textContent = 'Choose a dataset with a completed download to estimate how many passes these steps make.';
    if (warning) warning.hidden = true;
    return;
  }
  hint.textContent = `${fmtCompact(budget.tokensSeen)} planned tokens · ≈${fmtNum(budget.epochs, 1)} epochs over ${fmtInt(budget.trainRows)} train rows (${fmtCompact(budget.trainTokens)} est. tokens)`;
  if (!warning) return;
  const high = isNum(budget.epochs) && budget.epochs > 10;
  warning.hidden = !high;
  warning.textContent = high
    ? `That is about ${fmtNum(budget.epochs, 1)} passes over this ${fmtInt(budget.rows)}-row dataset. Expect memorization, not generalization; lower max steps or download a larger slice.`
    : '';
}

function updateContextWarning() {
  const seq = Number($('#seq_len')?.value || 0);
  const warn = $('#ctx-warning');
  if (warn) warn.hidden = seq <= 2048;
}

function contextNote(seq, total, mode) {
  if (seq === 4096) {
    return '4096 fits this card in fast mode (~5.6 GB measured, about 4.3 s per optimizer step). Full mode is launch-bound by the token-by-token sidecars and can take minutes per step; use 512 for a full-graph pass.';
  }
  const tail = seq > 4096
    ? 'That is above the measured 4096 fit; drop to 4096 or lower if it OOMs.'
    : 'Full mode is launch-bound by the token-by-token sidecars and can take minutes per step.';
  return `${seq} context · estimated ~${total.toFixed(1)} GB in ${mode} mode. ${tail}`;
}

function updateVramEstimate() {
  const seq = Number($('#seq_len')?.value || 4096);
  const rank = Number($('#lora_r')?.value || 16);
  const base = 1.1;
  const overhead = 1.0;
  const activations = (seq / 1024) * 0.95;
  const lora = (rank / 16) * 0.28;
  const mode = $('#train_mode')?.value || 'fast';
  const modePenalty = mode === 'full' ? 0.6 : 0;
  const total = base + overhead + activations + lora + modePenalty;
  const free = S.gpu && isNum(S.gpu.mem_total) && isNum(S.gpu.mem_used)
    ? Math.max(0, (gpuTotalGb(S.gpu) || 0) - (gpuUsedGb(S.gpu) || 0))
    : null;
  const badge = $('#vram-badge');
  if (badge) {
    badge.textContent = `~${total.toFixed(1)} GB`;
    badge.className = `badge ${free !== null && total > free * 0.95 ? 'warn' : 'neutral'}`;
    badge.title = free !== null ? `${free.toFixed(1)} GB free on the GPU` : 'Rough estimate';
  }
  setText('#est-detail', `4-bit base ~${base.toFixed(1)} GB · activations ~${activations.toFixed(1)} GB · LoRA/optim ~${lora.toFixed(1)} GB · ${mode} graph${free !== null ? ` · ${free.toFixed(1)} GB free` : ''}`);
  const warning = $('#ctx-warning');
  if (warning) {
    warning.textContent = !warning.hidden && free !== null && total > free
      ? `Estimated ~${total.toFixed(1)} GB exceeds the ${free.toFixed(1)} GB free on the GPU. ${seq} may OOM; drop to a smaller context if it does.`
      : contextNote(seq, total, mode);
  }
}

function collectRunConfig() {
  const model = $('input[name="model"]:checked')?.value;
  const datasetId = $('#dataset-select')?.value;
  const name = ($('#run-name')?.value || '').trim();
  if (!model) throw new Error('Choose a model.');
  if (!datasetId) throw new Error('Choose an installed dataset. Download one in Datasets first.');
  if (!name) throw new Error('Give the run a name.');
  const num = (id, fallback) => {
    const v = Number($(id)?.value);
    return Number.isFinite(v) ? v : fallback;
  };
  return {
    name,
    model,
    dataset_id: datasetId,
    seq_len: num('#seq_len', 4096),
    batch_size: 1,
    grad_accum: num('#grad_accum', 8),
    max_steps: num('#max_steps', 100),
    epochs: 1,
    lr: num('#lr', 0.0002),
    weight_decay: num('#weight_decay', 0.01),
    warmup_steps: num('#warmup_steps', 5),
    lr_scheduler: $('#lr_scheduler')?.value || 'linear',
    lora_r: num('#lora_r', 16),
    lora_alpha: num('#lora_alpha', 32),
    lora_dropout: num('#lora_dropout', 0.05),
    max_grad_norm: num('#max_grad_norm', 1),
    eval_steps: num('#eval_steps', 25),
    save_steps: num('#save_steps', 25),
    seed: num('#seed', 3407),
    load_in_4bit: Boolean($('#load_in_4bit')?.checked),
    gradient_checkpointing: Boolean($('#gradient_checkpointing')?.checked),
    packing: Boolean($('#packing')?.checked),
    train_mode: $('#train_mode')?.value || 'fast',
    resume_from: ($('#resume_from')?.value || '').trim() || null,
  };
}

function updateStartAvailability() {
  const btn = $('#start-run');
  if (!btn) return;
  const missing = !S.models.length || !S.datasets.length;
  const active = isRunActive();
  btn.disabled = missing || active;
  btn.textContent = active ? 'A run is active' : 'Start run';
  btn.title = active ? `Run ${activeRun().id} is ${activeRun().state}` : missing ? 'Choose a model and an installed dataset' : '';
}

async function startRun(event) {
  event.preventDefault();
  const errorBox = $('#form-error');
  if (errorBox) errorBox.hidden = true;
  const btn = $('#start-run');
  if (btn.disabled) return;
  let body;
  try {
    body = collectRunConfig();
  } catch (err) {
    if (errorBox) {
      errorBox.textContent = err.message;
      errorBox.hidden = false;
    }
    return;
  }
  const budget = budgetFromForm();
  if (budget && isNum(budget.epochs) && budget.epochs > 10) {
    const ok = await confirmDialog({
      title: `This run will make ~${fmtNum(budget.epochs, 1)} passes`,
      body: `${fmtCompact(budget.tokensSeen)} planned token positions over about ${fmtCompact(budget.trainTokens)} training tokens (${fmtInt(budget.trainRows)} rows). This is a memorization run, not language training. Continue anyway?`,
      confirmLabel: 'Start anyway',
    });
    if (!ok) return;
  }
  btn.disabled = true;
  btn.textContent = 'Starting…';
  try {
    const result = await api('/runs', { method: 'POST', body });
    toast(`Run ${result.id} started`, 'ok');
    await loadRuns();
    await openRun(result.id);
  } catch (err) {
    if (errorBox) {
      errorBox.textContent = err.message;
      errorBox.hidden = false;
    }
    toast(err.message, 'bad');
    btn.disabled = false;
    btn.textContent = 'Start run';
  }
}

function renderNewRun() {
  renderModelCards();
  renderDatasetSelect();
  updateVramEstimate();
  updateContextWarning();
  updateModelWarning();
  updateEpochEstimate();
  updateStartAvailability();
}

/* ---------------- datasets ---------------- */

async function searchDatasets(query) {
  const q = String(query || '').trim();
  const box = $('#ds-results');
  if (!box) return;
  if (!q) {
    box.replaceChildren(el('div', { class: 'empty small', text: 'Type a dataset name or pick a shortcut.' }));
    return;
  }
  box.replaceChildren(el('div', { class: 'empty small', text: 'Searching the Hub…' }));
  try {
    const data = await api(`/datasets/search?q=${encodeURIComponent(q)}&limit=25`);
    S.searchResults = Array.isArray(data.items) ? data.items : [];
    renderSearchResults();
  } catch (err) {
    box.replaceChildren(el('div', { class: 'empty small', text: `Search failed: ${err.message}` }));
  }
}

function renderSearchResults() {
  const box = $('#ds-results');
  if (!box) return;
  clear(box);
  if (!S.searchResults.length) {
    box.append(el('div', { class: 'empty small', text: 'No datasets matched.' }));
    return;
  }
  for (const item of S.searchResults) {
    const id = item.id || item.repo || item.name;
    const btn = el('button', { type: 'button', class: `result-item${S.selectedDataset === id ? ' selected' : ''}`, dataset: { repo: id } },
      el('div', { class: 'result-id', text: id }),
      el('div', { class: 'result-meta' },
        el('span', { text: `${fmtCompact(item.downloads)} downloads` }),
        el('span', { text: `${fmtCompact(item.likes)} likes` }),
        item.license ? el('span', { class: 'chip', text: item.license }) : null,
        item.gated ? el('span', { class: 'chip', text: 'gated' }) : null,
      ),
    );
    btn.addEventListener('click', () => {
      S.selectedDataset = id;
      $$('#ds-results .result-item').forEach((n) => n.classList.toggle('selected', n.dataset.repo === id));
      loadDatasetInfo(id);
    });
    box.append(btn);
  }
}

async function maybeSeedDatasetSearch() {
  if (S.searchResults.length || S.selectedDataset) return;
  const input = $('#ds-search');
  if (input && input.value.trim()) {
    searchDatasets(input.value);
  }
}

async function loadDatasetInfo(repo) {
  const panel = $('#ds-detail');
  if (!panel) return;
  panel.replaceChildren(el('div', { class: 'empty small', text: 'Loading dataset info…' }));
  try {
    const info = await api(`/datasets/info?repo=${encodeURIComponent(repo)}`);
    S.datasetInfo = info;
    renderDatasetDetail(info);
  } catch (err) {
    panel.replaceChildren(el('div', { class: 'empty small', text: `Could not load info: ${err.message}` }));
  }
}

function renderDatasetDetail(info) {
  const panel = $('#ds-detail');
  if (!panel) return;
  clear(panel);
  const configs = Array.isArray(info.configs) ? info.configs : [];
  panel.append(
    el('div', { class: 'ds-title' },
      el('div', {},
        el('div', { class: 'eyebrow', text: 'HUGGING FACE DATASET' }),
        el('div', { class: 'ds-repo', text: info.id || '—' }),
      ),
      el('div', {},
        info.gated ? el('span', { class: 'chip', text: 'gated' }) : null,
        info.license ? el('span', { class: 'chip', text: info.license }) : null,
      ),
    ),
    el('p', { class: 'ds-desc', text: info.description || 'No description provided.' }),
  );

  if (!configs.length) {
    panel.append(el('div', { class: 'empty small', text: 'No configs or splits reported for this dataset.' }));
    return;
  }

  const configSelect = el('select', { class: 'input', id: 'ds-config' },
    ...configs.map((c) => el('option', { value: c.name || 'default', text: c.name || '(default)' })),
  );
  const splitSelect = el('select', { class: 'input', id: 'ds-split' });
  const splitInfo = el('div', { class: 'splits' });

  const fillSplits = () => {
    const cfg = configs.find((c) => (c.name || 'default') === configSelect.value) || configs[0];
    const splits = Array.isArray(cfg?.splits) ? cfg.splits : [];
    setSelectOptions(splitSelect, splits.map((s) => ({
      value: s.name,
      label: `${s.name} · ${fmtInt(s.rows)} rows · ${fmtBytes(s.bytes)}`,
    })));
    clear(splitInfo);
    if (!splits.length) {
      splitInfo.append(el('div', { class: 'empty small', text: 'No splits reported.' }));
      return;
    }
    const table = el('table', { class: 'split-table' },
      el('thead', {}, el('tr', {}, el('th', { text: 'Split' }), el('th', { class: 'num', text: 'Rows' }), el('th', { class: 'num', text: 'Size' }))),
      el('tbody', {}, ...splits.map((s) => el('tr', {},
        el('td', {}, el('span', { class: 'mono', text: s.name })),
        el('td', { class: 'num', text: fmtInt(s.rows) }),
        el('td', { class: 'num', text: fmtBytes(s.bytes) }),
      ))),
    );
    splitInfo.append(table);
  };
  configSelect.addEventListener('change', fillSplits);
  splitSelect.addEventListener('change', () => {});
  fillSplits();

  const previewWrap = el('div', { class: 'preview-wrap', hidden: true });
  const previewBtn = el('button', { type: 'button', class: 'btn ghost small', text: 'Preview rows' });
  previewBtn.addEventListener('click', async () => {
    previewBtn.disabled = true;
    previewBtn.textContent = 'Loading…';
    try {
      const data = await api('/datasets/preview', {
        method: 'POST',
        body: {
          repo: info.id,
          config: configSelect.value,
          split: splitSelect.value,
          rows: 8,
          text_field: textFieldInput.value.trim() || null,
          format: formatSelect.value,
        },
      });
      renderPreview(previewWrap, data);
      previewWrap.hidden = false;
    } catch (err) {
      toast(`Preview failed: ${err.message}`, 'bad');
    } finally {
      previewBtn.disabled = false;
      previewBtn.textContent = 'Preview rows';
    }
  });

  const nameInput = el('input', { class: 'input', id: 'ds-name', value: defaultDatasetName(info.id, configSelect.value, splitSelect.value) });
  const textFieldInput = el('input', { class: 'input', id: 'ds-text-field', placeholder: 'auto-detect' });
  const formatSelect = el('select', { class: 'input', id: 'ds-format' },
    el('option', { value: 'auto', text: 'auto-detect' }),
    el('option', { value: 'text', text: 'raw text' }),
    el('option', { value: 'chat', text: 'chat messages' }),
  );
  const rowsInput = el('input', { class: 'input mono', id: 'ds-rows', type: 'number', min: '1', step: '1000', placeholder: 'all rows (full)' });
  const fullCheck = el('input', { type: 'checkbox', id: 'ds-full' });
  const fullLabel = el('label', { class: 'field check-field' }, fullCheck, 'Download the full split');
  const submit = el('button', { class: 'btn primary', type: 'submit', text: 'Download dataset' });

  const form = el('form', { class: 'ds-form' },
    el('div', { class: 'field-grid' },
      el('label', { class: 'field span-2' }, 'Local name', nameInput),
      el('label', { class: 'field' }, 'Config', configSelect),
      el('label', { class: 'field' }, 'Split', splitSelect),
      el('label', { class: 'field' }, 'Text field', textFieldInput),
      el('label', { class: 'field' }, 'Format', formatSelect),
      el('label', { class: 'field' }, 'Rows (slice cap)', rowsInput),
      el('div', { class: 'field' }, fullLabel),
    ),
    el('p', { class: 'hint', text: 'Streaming download writes parquet shards under TrainWebsite/data. A row cap is strongly recommended for experiments; full C4 is 305 GB.' }),
    el('div', { class: 'form-foot' }, el('div', { class: 'estimate mono', text: '' }), submit),
  );

  fullCheck.addEventListener('change', () => {
    rowsInput.disabled = fullCheck.checked;
    if (fullCheck.checked) rowsInput.value = '';
  });
  configSelect.addEventListener('change', () => {
    nameInput.value = defaultDatasetName(info.id, configSelect.value, splitSelect.value);
  });
  splitSelect.addEventListener('change', () => {
    nameInput.value = defaultDatasetName(info.id, configSelect.value, splitSelect.value);
  });

  form.addEventListener('submit', async (event) => {
    event.preventDefault();
    const wantsFull = fullCheck.checked;
    const rows = wantsFull ? null : Number(rowsInput.value) || null;
    let full = wantsFull;
    if (!full && !rows) {
      const ok = await confirmDialog({
        title: 'No row cap',
        body: 'The row field is empty, so this download will stream the entire split. This can be hundreds of gigabytes for C4. Tick “Download the full split” or enter a row cap if that is not what you want.',
        confirmLabel: 'Stream full split',
      });
      if (!ok) return;
      full = true;
    }
    if (full) {
      const ok = await confirmDialog({
        title: 'Download the full split?',
        body: `${info.id} / ${configSelect.value} / ${splitSelect.value} will stream until the split is exhausted. This can be hundreds of gigabytes and take a long time. You can stop the download from this panel.`,
        confirmLabel: 'Download full split',
      });
      if (!ok) return;
    }
    submit.disabled = true;
    submit.textContent = 'Starting…';
    try {
      const result = await api('/datasets/download', {
        method: 'POST',
        body: {
          repo: info.id,
          config: configSelect.value,
          split: splitSelect.value,
          rows,
          text_field: textFieldInput.value.trim() || null,
          format: formatSelect.value,
          name: nameInput.value.trim() || null,
          full,
        },
      });
      toast(`Download queued: ${result.job_id || 'ok'}`, 'ok');
      await loadDatasetJobs();
    } catch (err) {
      toast(`Download failed: ${err.message}`, 'bad');
    } finally {
      submit.disabled = false;
      submit.textContent = 'Download dataset';
    }
  });

  panel.append(
    splitInfo,
    el('div', { style: 'margin-top:10px' }, previewBtn),
    previewWrap,
    form,
  );
}

function defaultDatasetName(repo, config, split) {
  const clean = String(repo || 'dataset').replace(/[^a-zA-Z0-9._-]+/g, '-');
  const cfg = config && config !== 'default' ? `-${config}` : '';
  return `${clean}${cfg}-${split || 'train'}`.slice(0, 90);
}

function renderPreview(wrap, data) {
  clear(wrap);
  const columns = Array.isArray(data.columns) ? data.columns : [];
  const rows = Array.isArray(data.rows) ? data.rows : [];
  if (!columns.length || !rows.length) {
    wrap.append(el('div', { class: 'empty small', text: 'Preview returned no rows.' }));
    return;
  }
  const table = el('table', { class: 'preview-table' },
    el('thead', {}, el('tr', {}, ...columns.map((c) => el('th', { text: c })))),
    el('tbody', {}, ...rows.map((row) => el('tr', {}, ...columns.map((c) => {
      let value;
      if (Array.isArray(row)) value = row[columns.indexOf(c)];
      else if (row && typeof row === 'object') value = row[c];
      else value = row;
      if (value === null || value === undefined) value = '';
      if (typeof value === 'object') value = JSON.stringify(value);
      const text = String(value).replace(/\s+/g, ' ').trim();
      return el('td', { text: text.length > 180 ? `${text.slice(0, 180)}…` : text, title: text });
    })))),
  );
  wrap.append(table);
}

async function loadInstalledDatasets() {
  try {
    const data = await api('/datasets');
    S.datasets = Array.isArray(data.items) ? data.items : [];
    S.datasetsError = null;
    renderInstalledDatasets();
    renderDatasetSelect();
  } catch (err) {
    S.datasetsError = err.message;
    const box = $('#ds-installed');
    if (box) box.replaceChildren(el('div', { class: 'empty small', text: `Could not load datasets: ${err.message}` }));
  }
}

function renderInstalledDatasets() {
  const box = $('#ds-installed');
  if (!box) return;
  clear(box);
  if (!S.datasets.length) {
    box.append(el('div', { class: 'empty small', text: 'No local datasets yet.' }));
    return;
  }
  for (const ds of S.datasets) {
    const useBtn = el('button', { class: 'btn ghost small', type: 'button', text: 'Use' });
    useBtn.addEventListener('click', () => {
      go('new');
      setTimeout(() => {
        const select = $('#dataset-select');
        if (select) {
          select.value = ds.id;
          updateStartAvailability();
        }
      }, 30);
    });
    const delBtn = el('button', { class: 'btn danger small', type: 'button', text: 'Delete' });
    delBtn.addEventListener('click', async () => {
      const ok = await confirmDialog({
        title: 'Delete local dataset?',
        body: `${ds.name} (${fmtBytes(ds.bytes)}) will be removed from TrainWebsite/data. Runs that reference it keep their logs and adapters.`,
        confirmLabel: 'Delete dataset',
      });
      if (!ok) return;
      try {
        await api(`/datasets/${encodeURIComponent(ds.id)}`, { method: 'DELETE' });
        toast('Dataset deleted', 'ok');
        await loadInstalledDatasets();
      } catch (err) {
        toast(`Delete failed: ${err.message}`, 'bad');
      }
    });
    box.append(el('div', { class: 'installed-row' },
      el('div', { class: 'installed-top' },
        el('span', { class: 'installed-name', text: ds.name || ds.id, title: ds.repo || ds.id }),
        el('div', { class: 'row-actions' }, useBtn, delBtn),
      ),
      el('div', { class: 'installed-meta' },
        el('span', { text: ds.repo || '—' }),
        el('span', { text: `${fmtCompact(ds.rows)} rows` }),
        el('span', { text: fmtBytes(ds.bytes) }),
        el('span', { text: ds.format || 'auto' }),
        ds.full ? el('span', { class: 'chip', text: 'full split' }) : null,
        Number(ds.skipped_rows) > 0
          ? el('span', { text: `skipped ${fmtInt(ds.skipped_rows)} blank` })
          : null,
        el('span', { text: ds.created_at ? timeAgo(ds.created_at) : '—' }),
      ),
    ));
  }
}

async function loadDatasetJobs() {
  try {
    const data = await api('/datasets/jobs');
    S.datasetJobs = Array.isArray(data.items) ? data.items : [];
    renderDatasetJobs();
    const active = S.datasetJobs.some((j) => ['queued', 'running', 'cancelling'].includes(j.state));
    if (active && S.view === 'datasets') setTimeout(() => { if (S.view === 'datasets') loadDatasetJobs(); }, 2000);
  } catch {
    /* ignore */
  }
}

function renderDatasetJobs() {
  const box = $('#ds-jobs');
  if (!box) return;
  clear(box);
  if (!S.datasetJobs.length) {
    box.append(el('div', { class: 'empty small', text: 'No active downloads.' }));
    return;
  }
  for (const job of S.datasetJobs) {
    const total = Number(job.rows_target) || Number(job.rows_total) || 0;
    const done = Number(job.rows_done) || 0;
    const pct = job.state === 'completed' ? 100 : (total > 0 ? clamp((done / total) * 100, 0, 100) : 0);
    const indeterminate = total <= 0 && ['queued', 'running'].includes(job.state);
    const canCancel = ['queued', 'running', 'cancelling'].includes(job.state);
    const stopBtn = el('button', {
      class: 'btn danger small',
      type: 'button',
      text: job.state === 'cancelling' ? 'Cancelling…' : 'Stop',
    });
    stopBtn.disabled = job.state === 'cancelling';
    stopBtn.addEventListener('click', async () => {
      stopBtn.disabled = true;
      try {
        await api(`/datasets/jobs/${encodeURIComponent(job.id)}/cancel`, { method: 'POST' });
        toast('Download cancel requested', 'warn');
        await loadDatasetJobs();
      } catch (err) {
        toast(`Could not cancel download: ${err.message}`, 'bad');
        stopBtn.disabled = false;
      }
    });
    const badgeClass = job.state === 'completed'
      ? 'done'
      : (job.state === 'failed' || job.state === 'cancelled') ? 'bad' : 'warn';
    box.append(el('div', { class: 'job-row' },
      el('div', { class: 'job-top' },
        el('span', { class: 'installed-name', text: job.name || job.repo || job.id }),
        el('div', { class: 'row-actions' },
          el('span', { class: `badge ${badgeClass}`, text: job.state || '—' }),
          canCancel ? stopBtn : null,
        ),
      ),
      el('div', { class: `bar${indeterminate ? ' indeterminate' : ''}`, attrs: { role: 'progressbar', 'aria-valuemin': 0, 'aria-valuemax': 100, 'aria-valuenow': Math.round(pct) } },
        el('div', { class: 'bar-fill', style: `width:${indeterminate ? 35 : pct}%` }),
      ),
      el('div', { class: 'job-meta' },
        el('span', { text: `${fmtCompact(done)}${total ? ` / ${fmtCompact(total)}` : ''} rows` }),
        el('span', { text: fmtBytes(job.bytes_done || 0) }),
        job.message ? el('span', { text: job.message }) : null,
      ),
    ));
  }
}

async function downloadAll(mode) {
  const full = mode === 'full';
  if (full) {
    const ok = await confirmDialog({
      title: 'Download all five datasets in full?',
      body: 'This is about 347 GB: TinyStories 7.6 GB, FineWeb-Edu 10BT 28.5 GB, SmolTalk 4.2 GB, UltraChat 200k 1.6 GB and C4 en 305 GB. C4 alone can take days. Training experiments should use a 100k-row slice instead.',
      confirmLabel: 'Download ~347 GB',
    });
    if (!ok) return;
  }
  try {
    const result = await api('/datasets/download-all', { method: 'POST', body: { mode, rows: full ? null : 100000 } });
    const count = Array.isArray(result.jobs) ? result.jobs.length : 0;
    toast(`${count} download job${count === 1 ? '' : 's'} queued`, 'ok');
    await loadDatasetJobs();
  } catch (err) {
    toast(`Download all failed: ${err.message}`, 'bad');
  }
}

/* ---------------- runs table / compare ---------------- */

function renderRunsTable() {
  const body = $('#runs-body');
  if (!body) return;
  const filter = ($('#runs-filter')?.value || '').trim().toLowerCase();
  let rows = S.runs.filter((r) => {
    if (!filter) return true;
    return [r.id, r.name, r.model, r.dataset_id, r.state].some((v) => String(v || '').toLowerCase().includes(filter));
  });
  const dir = S.sort.dir === 'asc' ? 1 : -1;
  rows = rows.slice().sort((a, b) => {
    const av = a[S.sort.key];
    const bv = b[S.sort.key];
    if (isNum(av) && isNum(bv)) return (av - bv) * dir;
    return String(av ?? '').localeCompare(String(bv ?? '')) * dir;
  });

  clear(body);
  if (!rows.length) {
    body.append(el('tr', {}, el('td', { colspan: 10 }, el('div', { class: 'empty small', text: 'No runs match.' }))));
    return;
  }
  for (const run of rows) {
    const checked = S.compareIds.includes(run.id);
    const checkbox = el('input', { type: 'checkbox', class: 'cmp-check', checked, 'aria-label': `Compare ${run.name || run.id}` });
    checkbox.disabled = !checked && S.compareIds.length >= 2;
    checkbox.addEventListener('click', (event) => event.stopPropagation());
    checkbox.addEventListener('change', () => {
      if (checkbox.checked) {
        if (S.compareIds.length >= 2) {
          checkbox.checked = false;
          return;
        }
        S.compareIds.push(run.id);
      } else {
        S.compareIds = S.compareIds.filter((id) => id !== run.id);
      }
      updateCompareButton();
      renderRunsTable();
    });
    const tr = el('tr', { class: run.id === S.runId ? 'active' : '' },
      el('td', {}, checkbox),
      el('td', {},
        el('div', { class: 'row-name', text: run.name || run.id }),
        el('div', { class: 'row-sub', text: run.id }),
      ),
      el('td', {}, el('span', { class: 'chip', text: run.model || '—' })),
      el('td', { class: 'mono small', text: run.dataset_id || '—', title: run.dataset_id || '' }),
      el('td', {}, el('span', { class: `badge ${RUN_STATE_CLASS[run.state] || 'neutral'}`, text: run.state || '—' })),
      el('td', { class: 'num', text: `${fmtInt(run.step)}/${fmtInt(run.max_steps)}` }),
      el('td', { class: 'num', text: fmtNum(run.loss, 3) }),
      el('td', { class: 'num', text: fmtNum(run.eval_loss, 3) }),
      el('td', { class: 'num', text: fmtPct(run.token_acc, 1) }),
      el('td', { text: run.created_at ? timeAgo(run.created_at) : '—' }),
    );
    tr.addEventListener('click', () => openRun(run.id));
    body.append(tr);
  }
  updateCompareButton();
}

function updateCompareButton() {
  const btn = $('#runs-compare');
  if (!btn) return;
  btn.textContent = `Compare selected (${S.compareIds.length})`;
  btn.disabled = S.compareIds.length < 2;
}

async function renderCompare() {
  if (S.compareIds.length < 2) return;
  const panel = $('#compare-panel');
  panel.hidden = false;
  const ids = S.compareIds.slice(0, 2);
  const colors = [PALETTE.blue, PALETTE.teal];
  const series = [];
  const rows = [];
  try {
    for (let i = 0; i < ids.length; i += 1) {
      const id = ids[i];
      const meta = await api(`/runs/${encodeURIComponent(id)}`);
      const data = await api(`/runs/${encodeURIComponent(id)}/metrics?since=0`);
      const metrics = Array.isArray(data.items) ? data.items : [];
      const pts = decimate(metrics.filter((m) => m.type === 'step' && isNum(m.loss)).map((m) => [m.step, m.loss]));
      const summary = meta.summary || {};
      const label = summary.name || id;
      series.push({ key: id, label, color: colors[i], points: pts });
      rows.push({ id, label, model: summary.model, step: summary.step, max: summary.max_steps, loss: summary.loss, eval: summary.eval_loss, acc: summary.token_acc });
    }
  } catch (err) {
    toast(`Compare failed: ${err.message}`, 'bad');
    return;
  }
  setChart($('#chart-compare'), series, {});
  renderLegend('#legend-compare', series);
  const table = el('table', { class: 'table', style: 'margin-top:12px' },
    el('thead', {}, el('tr', {}, el('th', { text: 'Run' }), el('th', { text: 'Model' }), el('th', { class: 'num', text: 'Step' }), el('th', { class: 'num', text: 'Loss' }), el('th', { class: 'num', text: 'Eval' }), el('th', { class: 'num', text: 'Acc' }))),
    el('tbody', {}, ...rows.map((r) => el('tr', {},
      el('td', { text: r.label }),
      el('td', {}, el('span', { class: 'chip', text: r.model || '—' })),
      el('td', { class: 'num', text: `${fmtInt(r.step)}/${fmtInt(r.max)}` }),
      el('td', { class: 'num', text: fmtNum(r.loss, 3) }),
      el('td', { class: 'num', text: fmtNum(r.eval, 3) }),
      el('td', { class: 'num', text: fmtPct(r.acc, 1) }),
    ))),
  );
  $('#compare-table').replaceChildren(table);
  requestAnimationFrame(() => drawChart($('#chart-compare')));
}

/* ---------------- export ---------------- */

async function loadExportRuns() {
  try {
    if (!S.runs.length) await loadRuns();
    const select = $('#export-run');
    if (!select) return;
    const previous = select.value || S.exportRunId;
    setSelectOptions(select, S.runs.map((r) => ({
      value: r.id,
      label: `${r.name || r.id} · ${r.state} · step ${fmtInt(r.step)}`,
    })), { placeholder: S.runs.length ? null : 'No runs yet' });
    if (previous && S.runs.some((r) => r.id === previous)) select.value = previous;
    if (select.value) await loadExportCheckpoints(select.value);
    else {
      $('#export-start').disabled = true;
      $('#export-checkpoint').replaceChildren(el('option', { value: '', text: 'No checkpoint' }));
      $('#export-hint').textContent = 'Start a run first.';
    }
  } catch (err) {
    $('#export-hint').textContent = `Could not load runs: ${err.message}`;
  }
}

async function loadExportCheckpoints(runId) {
  S.exportRunId = runId;
  const select = $('#export-checkpoint');
  const start = $('#export-start');
  if (!select) return;
  select.replaceChildren(el('option', { value: '', text: 'Loading…' }));
  try {
    const data = await api(`/runs/${encodeURIComponent(runId)}`);
    const checkpoints = Array.isArray(data.checkpoints) ? data.checkpoints : [];
    if (!checkpoints.length) {
      select.replaceChildren(el('option', { value: '', text: 'No checkpoints yet' }));
      start.disabled = true;
      setText('#export-hint', 'No adapter checkpoints for this run yet. Save steps default to every 25.');
      return;
    }
    const sorted = checkpoints.slice().sort((a, b) => (b.step || 0) - (a.step || 0));
    setSelectOptions(select, sorted.map((c) => ({
      value: c.path || c.adapter || String(c.step),
      label: `step ${fmtInt(c.step)} · ${fmtBytes(c.size)}`,
    })));
    start.disabled = false;
    setText('#export-hint', `${sorted.length} checkpoint${sorted.length === 1 ? '' : 's'} available · the selected checkpoint is exported.`);
    await refreshExportStatus(runId);
  } catch (err) {
    select.replaceChildren(el('option', { value: '', text: 'Error' }));
    start.disabled = true;
    setText('#export-hint', `Could not load checkpoints: ${err.message}`);
  }
}

function updateExportKind() {
  const kind = $('#export-kind')?.value;
  const quantField = $('#quant-field');
  const notice = $('#gguf-notice');
  if (quantField) quantField.hidden = kind !== 'gguf';
  if (notice) notice.hidden = kind !== 'gguf';
}

async function startExport(event) {
  event.preventDefault();
  const runId = $('#export-run')?.value;
  const checkpoint = $('#export-checkpoint')?.value;
  const kind = $('#export-kind')?.value || 'merged';
  const quant = $('#export-quant')?.value || 'q4_k_m';
  if (!runId) return;
  if (!checkpoint) {
    toast('Choose a checkpoint first.', 'warn');
    return;
  }
  const btn = $('#export-start');
  btn.disabled = true;
  btn.textContent = 'Starting…';
  const body = { kind, quant, checkpoint };
  try {
    const result = await api(`/runs/${encodeURIComponent(runId)}/export`, { method: 'POST', body });
    toast(`Export started: ${result.job_id || 'ok'}`, 'ok');
    pollExport(runId);
  } catch (err) {
    toast(`Export failed: ${err.message}`, 'bad');
    btn.disabled = false;
    btn.textContent = 'Start export';
  }
}

function pollExport(runId) {
  if (S.exportPoll) clearInterval(S.exportPoll);
  const tick = async () => {
    try {
      await refreshExportStatus(runId);
    } catch {
      /* keep polling */
    }
  };
  tick();
  S.exportPoll = setInterval(tick, 2000);
  setTimeout(() => {
    if (S.exportPoll) {
      clearInterval(S.exportPoll);
      S.exportPoll = null;
    }
  }, 1000 * 60 * 60);
}

async function refreshExportStatus(runId) {
  try {
    const data = await api(`/runs/${encodeURIComponent(runId)}/export`);
    renderExportStatus(data);
  } catch (err) {
    if (err.status === 404) {
      setText('#export-state', 'no export yet');
      return;
    }
    setText('#export-state', `error: ${err.message}`);
  }
}

function renderExportStatus(data) {
  if (!data) return;
  const state = data.state || 'idle';
  setText('#export-state', state);
  const files = Array.isArray(data.files) ? data.files : [];
  const box = $('#export-files');
  clear(box);
  if (!files.length) {
    box.append(el('div', { class: 'empty small', text: state === 'running' ? 'Writing files…' : 'No export files yet.' }));
  } else {
    for (const file of files) {
      const copy = el('button', { class: 'btn ghost small', type: 'button', text: 'Copy path' });
      copy.addEventListener('click', async () => {
        try {
          await navigator.clipboard.writeText(file.path || file.name || '');
          toast('Path copied', 'ok');
        } catch {
          toast(file.path || file.name || '', 'warn', 7000);
        }
      });
      box.append(el('div', { class: 'file-row' },
        el('div', {},
          el('div', { class: 'file-name', text: file.name || file.path || 'file' }),
          el('div', { class: 'file-path', text: `${file.path || ''}${file.size ? ` · ${fmtBytes(file.size)}` : ''}` }),
        ),
        file.url ? el('a', { class: 'btn ghost small', href: file.url, text: 'Open' }) : copy,
      ));
    }
  }
  if (typeof data.message === 'string' && data.message) {
    setText('#export-state', `${state} · ${data.message}`);
  }
  // Show what was actually written, not only what was asked for (TW-38).
  const quantLine = $('#export-quant-line');
  if (quantLine) {
    if (data.effective_quant) {
      quantLine.hidden = false;
      quantLine.textContent = data.quant_fallback
        ? `Effective quant: ${data.effective_quant} (requested ${data.requested_quant}; the quantizer was not available)`
        : `Effective quant: ${data.effective_quant}`;
    } else {
      quantLine.hidden = true;
    }
  }
  if (done) loadServeCommand($('#export-run')?.value);
  const log = $('#export-log');
  if (log) log.textContent = data.log || '—';
  const done = ['completed', 'failed', 'stopped'].includes(state);
  const start = $('#export-start');
  start.disabled = ['queued', 'starting', 'running'].includes(state);
  start.textContent = start.disabled ? 'Exporting…' : 'Start export';
  if (done && S.exportPoll) {
    clearInterval(S.exportPoll);
    S.exportPoll = null;
  }
}

async function loadServeCommand(runId) {
  const block = $('#serve-block');
  if (!block || !runId) return;
  try {
    const data = await api(`/exports/${encodeURIComponent(runId)}/serve-command`);
    block.hidden = false;
    setText('#serve-command', data.command || '—');
    setText('#serve-hint', data.verified
      ? 'Weights match the manifest hash.'
      : 'No manifest hash recorded for this export; the loader will warn.');
    const copy = $('#serve-copy');
    if (copy) {
      copy.onclick = async () => {
        try {
          await navigator.clipboard.writeText(data.command || '');
          toast('Command copied', 'ok');
        } catch {
          toast(data.command || '', 'warn', 7000);
        }
      };
    }
  } catch {
    block.hidden = true;
  }
}

/* ---------------- doctor ---------------- */

async function loadDoctor() {
  try {
    const report = await api('/doctor');
    renderDoctor(report);
  } catch (err) {
    const box = $('#doctor-report');
    if (box) box.replaceChildren(el('div', { class: 'empty small', text: `Could not load report: ${err.message}` }));
  }
}

function renderDoctor(report) {
  const box = $('#doctor-report');
  if (!box) return;
  const doctorBtn = $('#doctor-run');
  if (doctorBtn) {
    const busy = Boolean(activeRun());
    doctorBtn.disabled = busy;
    doctorBtn.dataset.blocked = busy ? '1' : '';
    doctorBtn.title = busy ? 'Stop the active training run first' : '';
  }
  clear(box);
  if (!report || report.available === false) {
    box.append(el('div', { class: 'empty small', text: 'No report yet. Run the doctor to load the export, attach LoRA and measure checkpointed forward/backward at each context.' }));
    return;
  }
  setText('#doctor-time', report.generated_at || report.updated_at || report.timestamp || 'report loaded');
  const contexts = Array.isArray(report.contexts) ? report.contexts : Array.isArray(report.results) ? report.results : [];
  const cards = [
    ['CUDA', report.cuda === false ? 'no' : 'yes'],
    ['GPU', report.gpu || report.gpu_name || '—'],
    ['torch', report.torch || report.torch_version || '—'],
    ['bitsandbytes', report.bnb || report.bitsandbytes || '—'],
  ];
  box.append(el('div', { class: 'doctor-grid' }, ...cards.map(([k, v]) => el('div', { class: 'doctor-card' },
    el('div', { class: 'doctor-k', text: k.toUpperCase() }),
    el('div', { class: 'doctor-v', text: String(v) }),
  ))));

  if (contexts.length) {
    box.append(el('h4', { class: 'mini-head', text: 'Context checks' }));
    const list = el('div', { class: 'report-list' });
    for (const ctx of contexts) {
      const seq = ctx.seq_len ?? ctx.context ?? ctx.seq ?? '—';
      const ok = ctx.ok ?? ctx.passed ?? ctx.success;
      list.append(el('div', { class: 'doctor-row' },
        el('div', {},
          el('div', { text: `${fmtInt(seq)} tokens` }),
          el('div', { class: 'muted small', text: ctx.error || (ctx.peak_vram_gb ? `peak ${fmtNum(ctx.peak_vram_gb, 2)} GB · ${fmtNum(ctx.seconds, 2)}s` : '') }),
        ),
        el('span', { class: `badge ${ok ? 'ok' : 'bad'}`, text: ok ? 'pass' : 'fail' }),
      ));
    }
    box.append(list);
  }

  if (report.recommendation || report.summary) {
    box.append(el('p', { class: 'hint', text: report.recommendation || report.summary }));
  }
  const raw = el('details', { class: 'raw-json' },
    el('summary', { class: 'small muted', text: 'Raw report' }),
    el('pre', { text: JSON.stringify(report, null, 2) }),
  );
  box.append(raw);
}

async function runDoctor() {
  const btn = $('#doctor-run');
  btn.disabled = true;
  btn.textContent = 'Running…';
  setText('#doctor-time', 'starting…');
  try {
    await api('/doctor', { method: 'POST' });
    toast('Doctor started. Loading the export takes a minute.', 'ok');
    if (S.doctorPoll) clearInterval(S.doctorPoll);
    let ticks = 0;
    S.doctorPoll = setInterval(async () => {
      ticks += 1;
      try {
        const report = await api('/doctor');
        if (report && report.available !== false) {
          renderDoctor(report);
          clearInterval(S.doctorPoll);
          S.doctorPoll = null;
          btn.disabled = false;
          btn.textContent = 'Run doctor';
          toast('Doctor report updated', 'ok');
        }
      } catch {
        /* keep waiting */
      }
      if (ticks > 150) {
        clearInterval(S.doctorPoll);
        S.doctorPoll = null;
        btn.disabled = false;
        btn.textContent = 'Run doctor';
      }
    }, 2000);
  } catch (err) {
    toast(`Doctor failed to start: ${err.message}`, 'bad');
    btn.disabled = false;
    btn.textContent = 'Run doctor';
  }
}

/* ---------------- stop run ---------------- */

async function stopRun() {
  const summary = currentSummary();
  if (!summary) return;
  const ok = await confirmDialog({
    title: 'Stop this run?',
    body: `${summary.name || summary.id} will write a final checkpoint when it reaches a safe point, then exit. Completed steps are kept.`,
    confirmLabel: 'Stop run',
  });
  if (!ok) return;
  try {
    await api(`/runs/${encodeURIComponent(summary.id)}/stop`, { method: 'POST' });
    toast('Stop requested', 'warn');
    await loadRuns();
    await loadMetrics(summary.id, 0);
  } catch (err) {
    toast(`Stop failed: ${err.message}`, 'bad');
  }
}

/* ---------------- polling loops ---------------- */

function startPolling() {
  setInterval(loadGpu, 3000);
  setInterval(loadHealth, 12000);
  setInterval(loadRuns, 6000);
  setInterval(async () => {
    if (!S.runId || S.view !== 'overview') return;
    const id = S.runId;
    const summary = S.runs.find((r) => r.id === id);
    if (summary && !ACTIVE_STATES.has(summary.state) && S.metrics.length) return;
    const lastStep = latestMetric('step')?.step || 0;
    await loadMetrics(id, Math.max(0, lastStep - 1));
    await loadLog(id, S.logOffset);
    try {
      const run = await api(`/runs/${encodeURIComponent(id)}`);
      S.run = run;
      renderOverview();
    } catch {
      /* ignore */
    }
  }, 2500);
}

/* ---------------- bindings ---------------- */

function bindNav() {
  $$('.nav-item').forEach((btn) => {
    // The Internals entry is a link to another page, not a section of this one.
    if (btn.tagName === 'A') return;
    btn.addEventListener('click', () => go(btn.dataset.view));
  });
  $('#global-refresh').addEventListener('click', async () => {
    await Promise.allSettled([loadHealth(), loadModels(), loadDatasetsForRun(), loadRuns(), loadGpu()]);
    if (S.view === 'datasets') {
      await loadInstalledDatasets();
      await loadDatasetJobs();
    }
    if (S.view === 'doctor') await loadDoctor();
    if (S.view === 'export') await loadExportRuns();
    toast('Refreshed', 'ok', 1600);
  });
}

function bindOverview() {
  $('#ov-stop').addEventListener('click', stopRun);
  $('#loss-smooth').addEventListener('change', renderOverview);
  $('#loss-log').addEventListener('change', renderOverview);
  $('#acc-smooth').addEventListener('change', renderOverview);
  $('#log-filter').addEventListener('input', debounce(renderLog, 120));
  $('#log-autoscroll').addEventListener('change', () => {
    if ($('#log-autoscroll').checked) {
      const pre = $('#log-view');
      pre.scrollTop = pre.scrollHeight;
    }
  });
  $('#log-clear').addEventListener('click', () => {
    S.logText = '';
    renderLog();
  });
  $('#log-download').addEventListener('click', () => {
    const blob = new Blob([S.logText], { type: 'text/plain' });
    const a = el('a', { href: URL.createObjectURL(blob), download: `${S.runId || 'train'}.log` });
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  });
}

function bindNewRun() {
  $('#run-form').addEventListener('submit', startRun);
  $('#seq_len').addEventListener('change', () => {
    updateVramEstimate();
    updateContextWarning();
    updateEpochEstimate();
  });
  $('#lora_r').addEventListener('input', updateVramEstimate);
  $('#train_mode')?.addEventListener('change', updateVramEstimate);
  $('#dataset-select')?.addEventListener('change', () => {
    updateEpochEstimate();
    updateStartAvailability();
  });
  ['#max_steps', '#grad_accum'].forEach((selector) => {
    $(selector)?.addEventListener('input', updateEpochEstimate);
  });
  $('#packing')?.addEventListener('change', updateEpochEstimate);
  $$('#preset-buttons .preset').forEach((btn) => {
    btn.addEventListener('click', () => applyPreset(btn.dataset.preset));
  });
}

function bindDatasets() {
  $('#ds-search-form').addEventListener('submit', (event) => {
    event.preventDefault();
    searchDatasets($('#ds-search').value);
  });
  $$('.chip-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      $('#ds-search').value = btn.dataset.q;
      searchDatasets(btn.dataset.q);
    });
  });
  $('#ds-refresh-installed').addEventListener('click', () => {
    loadInstalledDatasets();
    loadDatasetJobs();
  });
  $('#download-all-slice').addEventListener('click', () => downloadAll('slice'));
  $('#download-all-full').addEventListener('click', () => downloadAll('full'));
}

function bindRuns() {
  $('#runs-refresh').addEventListener('click', loadRuns);
  $('#runs-filter').addEventListener('input', debounce(renderRunsTable, 120));
  $$('#runs-table thead th[data-sort]').forEach((th) => {
    th.addEventListener('click', () => {
      const key = th.dataset.sort;
      if (S.sort.key === key) S.sort.dir = S.sort.dir === 'asc' ? 'desc' : 'asc';
      else S.sort = { key, dir: key === 'created_at' ? 'desc' : 'asc' };
      renderRunsTable();
    });
  });
  $('#runs-compare').addEventListener('click', renderCompare);
  $('#compare-close').addEventListener('click', () => {
    $('#compare-panel').hidden = true;
  });
}

function bindExport() {
  $('#export-form').addEventListener('submit', startExport);
  $('#export-kind').addEventListener('change', updateExportKind);
  $('#export-run').addEventListener('change', () => {
    const id = $('#export-run').value;
    if (id) loadExportCheckpoints(id);
  });
  updateExportKind();
}

function bindDoctor() {
  $('#doctor-run').addEventListener('click', runDoctor);
}

/* ---------------- init ---------------- */

async function init() {
  bindModal();
  bindNav();
  bindOverview();
  bindNewRun();
  bindDatasets();
  bindRuns();
  bindExport();
  bindDoctor();
  initChartHover();

  window.addEventListener('hashchange', applyRoute);
  window.addEventListener('resize', debounce(redrawCharts, 100));

  applyRoute();
  await Promise.allSettled([loadHealth(), loadGpu(), loadModels(), loadDatasetsForRun(), loadRuns()]);
  renderNewRun();
  renderOverview();
  startPolling();
  setTimeout(redrawCharts, 120);
}

document.addEventListener('DOMContentLoaded', init);
