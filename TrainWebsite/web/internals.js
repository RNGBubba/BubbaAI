/* Internals viewer. Three views: the knowledge graph, the J-Space capture and
 * the Graph RAG trace. The J-Space grid fills from the capture's event stream,
 * one layer at a time, so a capture can be watched while it runs. The RAG trace
 * shows the seeds, the two-hop walk, the pack and the exact prompt block; it
 * runs on a throwaway copy of the store and never writes the live one. */

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));

const TABS = ['jspace', 'graph', 'rag'];
const state = {
  tab: 'graph',
  graph: null,
  types: new Set(),
  allTypes: [],
  typeCounts: new Map(),
  selected: null,
  cy: null,
  js: {
    models: [],
    jobId: null,
    mode: null,
    // True while a capture this page started is still running: the stop button
    // cancels the capture. False while a finished capture is replayed from a
    // history row, where the button only detaches the stream.
    live: false,
    hasResult: false,
    source: null,
    timer: null,
    startedAt: 0,
    meta: null,
    layers: new Map(),
    final: null,
    jacobian: null,
    steer: null,
    control: null,
    comparison: null,
    selected: { layer: null, position: null },
  },
  rag: {
    loaded: false,
    payload: null,
    busy: false,
    controller: null,
  },
};

const history = { items: [], loaded: false };

/* ------------------------------------------------------------------ helpers */

function el(tag, props = {}, children = []) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value === undefined || value === null) continue;
    if (key === 'class') node.className = value;
    else if (key === 'text') node.textContent = value;
    else if (key === 'hidden') node.hidden = Boolean(value);
    else node.setAttribute(key, String(value));
  }
  for (const child of [].concat(children)) {
    if (child === null || child === undefined) continue;
    node.append(child);
  }
  return node;
}

function setText(selector, value) {
  const node = $(selector);
  if (node) node.textContent = value;
}

function showError(message) {
  const box = $('#int-error');
  if (!box) return;
  box.textContent = message || '';
  box.hidden = !message;
}

function clearError() {
  showError('');
}

function clock(iso) {
  if (!iso) return '—';
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return String(iso);
  return date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
}

function bytes(value) {
  const size = Number(value) || 0;
  if (size < 1024) return `${size} B`;
  if (size < 1024 * 1024) return `${(size / 1024).toFixed(1)} kB`;
  return `${(size / (1024 * 1024)).toFixed(1)} MB`;
}

function typeColor(type) {
  let hash = 0;
  for (const char of String(type || '')) hash = (hash * 31 + char.codePointAt(0)) % 360;
  return `hsl(${hash}, 58%, 58%)`;
}

async function api(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    headers: { Accept: 'application/json', ...(options.headers || {}) },
  });
  const text = await response.text();
  let body = null;
  try {
    body = text ? JSON.parse(text) : null;
  } catch {
    body = null;
  }
  if (!response.ok) {
    const detail =
      (body && (body.detail || (body.error && body.error.message))) ||
      `HTTP ${response.status} ${response.statusText}`;
    throw new Error(String(detail));
  }
  return body;
}

/* -------------------------------------------------------------------- tabs */

function applyTab() {
  const raw = (location.hash || '').replace(/^#\/?/, '');
  const tab = TABS.includes(raw) ? raw : 'graph';
  state.tab = tab;
  for (const name of TABS) {
    const section = $(`#tab-${name}`);
    const button = $(`#tab-btn-${name}`);
    const active = name === tab;
    if (section) section.hidden = !active;
    if (button) {
      button.classList.toggle('active', active);
      button.setAttribute('aria-selected', active ? 'true' : 'false');
    }
  }
  setText('#page-title', tab === 'jspace' ? 'J-Space' : tab === 'rag' ? 'Graph RAG' : 'Graph knowledge');
  if (tab === 'graph' && state.cy) {
    window.requestAnimationFrame(() => {
      state.cy.resize();
      state.cy.fit(undefined, 32);
    });
  }
  if (tab === 'jspace') {
    // The chart canvas has no width while the tab is hidden.
    window.requestAnimationFrame(drawBars);
  }
  if (tab === 'rag' && !state.rag.loaded && !state.rag.busy) {
    // A reload keeps the last trace: it is read from disk, not re-run.
    void loadRagLatest();
  }
  // The list is a cheap in-memory read, and a tab open is the moment to show
  // what a capture or a trace just added.
  void loadHistory();
}

/* ------------------------------------------------------------------ status */

async function loadStatus() {
  let payload;
  try {
    payload = await api('/api/internals/status');
  } catch (error) {
    showError(`Could not read the internals status: ${error.message}`);
    setText('#pill-store .pill-text', 'store unavailable');
    return;
  }
  const store = payload.store || {};
  const snapshot = payload.snapshot || {};
  const views = payload.views || {};

  const storePill = $('#pill-store');
  storePill.classList.toggle('ok', Boolean(store.present && !payload.error));
  storePill.classList.toggle('bad', !store.present || Boolean(payload.error));
  setText('#pill-store .pill-text', store.present ? `store · ${bytes(store.bytes)}` : 'store missing');

  const snapshotPill = $('#pill-snapshot');
  const fresh = Boolean(snapshot.present) && !snapshot.stale;
  snapshotPill.classList.toggle('ok', fresh);
  snapshotPill.classList.toggle('warn', Boolean(snapshot.present) && !fresh);
  snapshotPill.classList.toggle('bad', !snapshot.present);
  setText(
    '#pill-snapshot .pill-text',
    snapshot.present
      ? `snapshot · ${snapshot.age_s === null ? '—' : `${Math.round(snapshot.age_s)} s`}`
      : 'no snapshot',
  );

  const banner = $('#int-banner-text');
  if (snapshot.present) {
    let text = `Snapshot taken at ${clock(snapshot.taken_at)}. Nothing here writes to the live store.`;
    if (snapshot.stale) {
      text += ` This copy is ${Math.round(snapshot.age_s || 0)} s old; refresh it to see new rows.`;
    }
    banner.textContent = text;
  } else {
    banner.textContent = payload.error || 'No snapshot of the memory store yet.';
  }

  const jspace = views.jspace || {};
  const avail = $('#js-avail');
  if (avail) {
    if (jspace.available === false && jspace.reason) {
      avail.textContent = jspace.reason;
      avail.hidden = false;
    } else {
      avail.hidden = true;
    }
  }
  const ragView = views.rag || {};
  const ragAvail = $('#rag-avail');
  if (ragAvail) {
    if (ragView.available === false && ragView.reason) {
      ragAvail.textContent = `The trace cannot run now: ${ragView.reason}`;
      ragAvail.hidden = false;
    } else {
      ragAvail.hidden = true;
    }
  }

  renderSnapshotKv(store, snapshot, payload.trainer);
  if (payload.error) showError(payload.error);
}

function renderSnapshotKv(store, snapshot, trainer) {
  const box = $('#int-snapshot-kv');
  if (!box) return;
  box.replaceChildren();
  const rows = [
    ['store', store.path || '—'],
    ['size', bytes(store.bytes)],
    ['modified', clock(store.modified_at)],
    ['mode', store.read_only ? 'read-only' : 'unknown'],
    ['snapshot', snapshot.present ? snapshot.path : 'none'],
    ['taken', snapshot.present ? clock(snapshot.taken_at) : '—'],
    ['age', snapshot.present && snapshot.age_s !== null ? `${Math.round(snapshot.age_s)} s` : '—'],
    ['trainer', trainer && trainer.active ? `run ${trainer.active}` : 'idle'],
  ];
  for (const [key, value] of rows) {
    box.append(el('dt', { text: key }));
    box.append(el('dd', { class: 'mono', text: String(value) }));
  }
}

/* ------------------------------------------------------------------- graph */

function graphQuery() {
  const params = new URLSearchParams();
  const chosen = [...state.types];
  if (chosen.length && chosen.length < state.allTypes.length) params.set('types', chosen.join(','));
  const asOf = $('#int-asof').value;
  if (asOf) params.set('as_of', `${asOf}T23:59:59Z`);
  if (!$('#int-expired').checked) params.set('expired', 'false');
  params.set('limit', '500');
  return params.toString();
}

async function loadGraph() {
  if (state.allTypes.length && state.types.size === 0) {
    state.graph = null;
    setText('#int-counts', 'No node type is selected.');
    renderCanvas([], [], {});
    loadContradictions();
    return;
  }
  let payload;
  try {
    payload = await api(`/api/internals/graph?${graphQuery()}`);
  } catch (error) {
    showError(`Could not read the graph: ${error.message}`);
    setText('#int-counts', 'No graph loaded.');
    return;
  }
  state.graph = payload;
  const meta = payload.meta || {};
  // A filtered response only names the types it kept, so the full type list and
  // its counts come from an unfiltered load. Otherwise unchecking one type
  // would delete its own checkbox.
  const chosen = [...state.types];
  const filtered = chosen.length > 0 && chosen.length < state.allTypes.length;
  const available = (meta.types || []).slice();
  const counts = new Map();
  for (const node of payload.nodes || []) {
    counts.set(node.type, (counts.get(node.type) || 0) + 1);
  }
  if (!filtered || !state.allTypes.length) {
    state.allTypes = available;
    state.typeCounts = counts;
    if (!state.types.size) state.types = new Set(available);
    for (const type of [...state.types]) {
      if (!available.includes(type)) state.types.delete(type);
    }
  }
  renderTypeFilters();
  renderCounts(meta);
  renderCanvas(payload.nodes || [], payload.edges || [], meta);
  const trunc = $('#int-trunc');
  trunc.hidden = !meta.truncated;
  if (meta.truncated) {
    trunc.textContent =
      `Truncated to ${meta.limit} elements: showing ${meta.node_count} of ${meta.matching_node_count} matching nodes ` +
      `and ${meta.edge_count} of ${meta.matching_edge_count} edges.`;
  }
  loadContradictions();
}

function renderTypeFilters() {
  const box = $('#int-types');
  if (!box) return;
  const types = state.allTypes;
  box.replaceChildren();
  if (!types.length) {
    box.append(el('div', { class: 'empty small', text: 'No node types in this snapshot.' }));
    return;
  }
  for (const type of types) {
    const id = `int-type-${type}`;
    const input = el('input', { type: 'checkbox', id });
    input.checked = state.types.has(type);
    input.addEventListener('change', () => {
      if (input.checked) state.types.add(type);
      else state.types.delete(type);
      loadGraph();
    });
    box.append(
      el('label', { class: 'int-type-row', for: id }, [
        input,
        el('span', { class: 'int-swatch', style: `background:${typeColor(type)}` }),
        el('span', { text: type }),
        el('span', {
          class: 'dim mono',
          style: 'margin-left:auto',
          text: String(state.typeCounts.get(type) || 0),
        }),
      ]),
    );
  }
}

function renderCounts(meta) {
  const box = $('#int-counts');
  if (!box) return;
  const store =
    meta.matching_node_count === meta.total_node_count
      ? ''
      : ` (store: ${meta.total_node_count} nodes, ${meta.total_edge_count} edges)`;
  box.textContent =
    `${meta.node_count} of ${meta.matching_node_count} matching nodes · ` +
    `${meta.edge_count} of ${meta.matching_edge_count} matching edges · ` +
    `${(meta.relations || []).length} relations${store} · snapshot ${clock(meta.snapshot_taken_at)}`;
  const banner = $('#int-banner-meta');
  if (banner) banner.textContent = `${meta.node_count} nodes · ${meta.edge_count} edges`;
}

function renderCanvas(nodes, edges, meta) {
  const container = $('#int-canvas');
  const note = $('#int-canvas-note');
  if (!container) return;
  if (!window.cytoscape) {
    if (state.cy) {
      state.cy.destroy();
      state.cy = null;
    }
    showError('vendor/cytoscape.min.js did not load. The graph cannot be drawn without it.');
    return;
  }
  if (!nodes.length) {
    if (state.cy) {
      state.cy.destroy();
      state.cy = null;
    }
    container.replaceChildren(el('div', { class: 'empty', text: 'No nodes match these filters.' }));
    note.hidden = true;
    return;
  }
  note.hidden = true;
  container.replaceChildren();

  const elements = [];
  for (const node of nodes) {
    elements.push({
      group: 'nodes',
      data: {
        id: node.id,
        label: node.name,
        type: node.type,
        color: typeColor(node.type),
        size: 22 + Math.min(Number(node.degree) || 0, 12) * 3,
        degree: Number(node.degree) || 0,
      },
    });
  }
  for (const edge of edges) {
    elements.push({
      group: 'edges',
      data: {
        id: edge.id,
        source: edge.src,
        target: edge.dst,
        label: edge.relation,
        expired: Boolean(edge.valid_to),
        valid_to: edge.valid_to || '',
      },
      classes: edge.valid_to ? 'expired' : '',
    });
  }

  if (state.cy) state.cy.destroy();
  state.cy = window.cytoscape({
    container,
    elements,
    wheelSensitivity: 0.2,
    minZoom: 0.2,
    maxZoom: 2.5,
    style: [
      {
        selector: 'node',
        style: {
          'background-color': 'data(color)',
          width: 'data(size)',
          height: 'data(size)',
          label: 'data(label)',
          color: '#c8d3df',
          'font-size': 9,
          'text-valign': 'bottom',
          'text-margin-y': 3,
          'text-max-width': 110,
          'text-wrap': 'ellipsis',
          'border-width': 1,
          'border-color': '#0b0e11',
        },
      },
      {
        selector: 'node:selected',
        style: { 'border-width': 3, 'border-color': '#4cc2ff' },
      },
      {
        selector: 'edge',
        style: {
          width: 1,
          'line-color': '#39434f',
          'target-arrow-color': '#39434f',
          'target-arrow-shape': 'triangle',
          'arrow-scale': 0.7,
          'curve-style': 'bezier',
          label: 'data(label)',
          'font-size': 7,
          color: '#8b97a6',
          'text-rotation': 'autorotate',
          'text-background-color': '#070809',
          'text-background-opacity': 0.75,
          'text-background-padding': 1,
        },
      },
      {
        selector: 'edge.expired',
        style: {
          'line-style': 'dashed',
          'line-color': '#3a3f46',
          'target-arrow-color': '#3a3f46',
          opacity: 0.5,
          color: '#5d6875',
        },
      },
      {
        selector: 'edge:selected',
        style: { 'line-color': '#4cc2ff', 'target-arrow-color': '#4cc2ff', width: 2, opacity: 1 },
      },
    ],
    layout: { name: 'cose', animate: false, padding: 28, nodeRepulsion: 9000, idealEdgeLength: 90 },
  });

  state.cy.on('tap', 'node', (event) => {
    const id = event.target.id();
    state.selected = id;
    void loadNode(id);
  });
  state.cy.on('tap', (event) => {
    if (event.target === state.cy) {
      state.cy.elements().unselect();
      state.selected = null;
      renderDetailEmpty();
    }
  });
  if (meta.as_of) {
    note.hidden = false;
    note.textContent = `Showing what existed on or before ${meta.as_of}.`;
  }
}

async function loadNode(id) {
  const box = $('#int-detail');
  if (box) box.replaceChildren(el('div', { class: 'empty small', text: 'Loading node…' }));
  let payload;
  try {
    payload = await api(`/api/internals/graph/node/${encodeURIComponent(id)}`);
  } catch (error) {
    if (box) box.replaceChildren(el('p', { class: 'form-error', text: `Could not read this node: ${error.message}` }));
    return;
  }
  if (state.cy) {
    const node = state.cy.$id(id);
    if (node && node.length) {
      state.cy.elements().unselect();
      node.select();
    }
  }
  renderDetail(payload);
}

function renderDetailEmpty() {
  const box = $('#int-detail');
  if (!box) return;
  box.replaceChildren(
    el('div', {
      class: 'empty small',
      text: 'Click a node in the graph to see its attributes, source record, assertions and neighbours.',
    }),
  );
  setText('#int-detail-sub', 'click a node');
  const badge = $('#int-detail-type');
  badge.hidden = true;
}

function renderDetail(payload) {
  const box = $('#int-detail');
  if (!box) return;
  const node = payload.node || {};
  const meta = payload.meta || {};
  setText('#int-detail-sub', node.name || 'node');
  const badge = $('#int-detail-type');
  badge.hidden = false;
  badge.textContent = node.type || 'node';
  box.replaceChildren();

  const facts = el('dl', { class: 'int-kv' });
  const rows = [
    ['id', node.id],
    ['confidence', Number(node.confidence || 0).toFixed(2)],
    ['edges', String(meta.neighbour_count ?? (payload.neighbours || []).length)],
    ['created', node.created_at],
    ['source', node.source_record || '—'],
  ];
  for (const [key, value] of rows) {
    facts.append(el('dt', { text: key }));
    facts.append(el('dd', { class: 'mono', text: String(value ?? '—') }));
  }
  box.append(facts);

  const aliases = node.aliases || [];
  if (aliases.length) {
    box.append(el('h4', { class: 'int-sub', text: 'Aliases' }));
    box.append(el('div', { class: 'int-note', text: aliases.join(' · ') }));
  }
  const attributes = node.attributes || {};
  const keys = Object.keys(attributes);
  if (keys.length) {
    box.append(el('h4', { class: 'int-sub', text: 'Attributes' }));
    const table = el('dl', { class: 'int-kv' });
    for (const key of keys) {
      const value = attributes[key];
      table.append(el('dt', { text: key }));
      table.append(
        el('dd', {
          class: 'mono',
          text: typeof value === 'string' ? value : JSON.stringify(value),
        }),
      );
    }
    box.append(table);
  }

  box.append(el('h4', { class: 'int-sub', text: `Source records (${(payload.records || []).length})` }));
  if (!(payload.records || []).length) {
    box.append(el('div', { class: 'empty small', text: 'No record is attached to this node.' }));
  } else {
    const list = el('div', { class: 'int-list' });
    for (const record of payload.records) {
      const card = el('div', { class: 'int-item' });
      card.append(el('div', { class: 'mono small', text: record.id }));
      card.append(
        el('div', {
          class: 'int-note',
          text: `${record.kind} · ${clock(record.created_at)} · confidence ${Number(record.confidence || 0).toFixed(2)}`,
        }),
      );
      if (record.excerpt) card.append(el('p', { class: 'int-note', style: 'margin-top:4px', text: record.excerpt }));
      list.append(card);
    }
    box.append(list);
  }

  const assertions = payload.assertions || [];
  box.append(el('h4', { class: 'int-sub', text: `Assertions (${assertions.length})` }));
  if (!assertions.length) {
    box.append(el('div', { class: 'empty small', text: 'No assertion names this node.' }));
  } else {
    const list = el('div', { class: 'int-list' });
    for (const assertion of assertions) {
      const sign = Number(assertion.polarity) === 1 ? '' : 'not ';
      list.append(
        el('div', { class: 'int-item' }, [
          el('div', {
            class: 'mono small',
            text: `${assertion.subject} ${assertion.predicate} ${sign}${assertion.object}`,
          }),
          el('div', {
            class: 'int-note',
            text: `${assertion.status} · confidence ${Number(assertion.confidence || 0).toFixed(2)} · ${assertion.record_id}`,
          }),
        ]),
      );
    }
    box.append(list);
  }

  const neighbours = payload.neighbours || [];
  box.append(el('h4', { class: 'int-sub', text: `Neighbours (${meta.neighbour_count ?? neighbours.length})` }));
  if (!neighbours.length) {
    box.append(el('div', { class: 'empty small', text: 'This node has no edges.' }));
  } else {
    const list = el('div', { class: 'int-list' });
    for (const neighbour of neighbours) {
      const arrow = neighbour.direction === 'out' ? '→' : '←';
      const button = el('button', { class: 'int-item', type: 'button' });
      button.append(
        el('div', { class: 'int-neighbour' }, [
          el('span', { class: 'mono dim', text: arrow }),
          el('span', { class: 'mono small', text: neighbour.relation }),
          el('span', { text: neighbour.name || neighbour.node_id }),
        ]),
      );
      const note = neighbour.valid_to
        ? `expired ${String(neighbour.valid_to).slice(0, 10)}`
        : neighbour.status || 'asserted';
      button.append(el('div', { class: 'int-note', text: note }));
      button.addEventListener('click', () => {
        state.selected = neighbour.node_id;
        void loadNode(neighbour.node_id);
      });
      list.append(button);
    }
    box.append(list);
  }
  if (meta.truncated) {
    box.append(el('p', { class: 'warn-inline', text: 'This list is truncated at the route limit.' }));
  }
}

/* --------------------------------------------------------- contradictions */

async function loadContradictions() {
  const box = $('#int-contradictions');
  if (!box) return;
  let payload;
  try {
    payload = await api('/api/internals/contradictions?status=all');
  } catch (error) {
    box.replaceChildren(el('div', { class: 'empty small', text: `Could not read contradictions: ${error.message}` }));
    return;
  }
  const items = payload.items || [];
  const meta = payload.meta || {};
  const statuses = meta.statuses || {};
  const total = Object.values(statuses).reduce((sum, value) => sum + Number(value || 0), 0);
  setText('#int-contra-sub', total ? `${total} recorded` : 'none recorded');
  box.replaceChildren();
  if (!items.length) {
    box.append(el('div', { class: 'empty small', text: 'No contradictions recorded in this snapshot.' }));
    return;
  }
  for (const item of items) {
    const card = el('button', { class: 'int-item', type: 'button' });
    card.append(el('div', { class: 'mono small', text: `${item.subject} · ${item.predicate}` }));
    const a = item.a ? `${item.a.object}` : 'missing';
    const b = item.b ? `${item.b.object}` : 'missing';
    card.append(el('div', { class: 'int-note', text: `${a}  vs  ${b}` }));
    card.append(el('div', { class: 'int-note', text: `${item.status} · ${clock(item.created_at)}` }));
    card.addEventListener('click', () => focusByName(item.subject));
    box.append(card);
  }
}

function focusByName(name) {
  const tabButton = $('#tab-btn-graph');
  if (tabButton) tabButton.click();
  if (!state.cy) return;
  const match = state.cy.nodes().filter((node) => node.data('label') === name);
  if (!match.length) {
    showError(`The subject "${name}" is not in the graph with the current filters.`);
    return;
  }
  clearError();
  const node = match[0];
  state.cy.elements().unselect();
  node.select();
  state.cy.animate({ center: { eles: node }, zoom: 1.2 }, { duration: 220 });
  state.selected = node.id();
  void loadNode(node.id());
}

/* ------------------------------------------------------------------ jspace */

const js = state.js;
const JS_EVENTS = [
  'status',
  'meta',
  'layer',
  'final',
  'jacobian',
  'stage',
  'intervention',
  'control',
  'done',
  'error',
];

function numberList(text) {
  const values = String(text || '')
    .split(/[,\s]+/)
    .map((part) => part.trim())
    .filter(Boolean)
    .map((part) => Number(part));
  if (values.some((value) => !Number.isFinite(value) || !Number.isInteger(value))) return undefined;
  return values.length ? values : undefined;
}

function clip(text, limit) {
  const value = String(text === null || text === undefined ? '' : text);
  return value.length > limit ? `${value.slice(0, limit - 1)}…` : value;
}

function setProgress(text) {
  setText('#js-progress-text', text);
}

function confidenceColor(value) {
  const clamped = Math.min(1, Math.max(0, Number(value) || 0));
  return `hsl(203 78% ${8 + Math.round(44 * clamped)}%)`;
}

function tokenForPosition(meta, position) {
  const texts = (meta && meta.token_texts) || [];
  const ids = (meta && meta.token_ids) || [];
  const offset = Number((meta && meta.tokens) || 0) - texts.length;
  const index = Number(position) - offset;
  if (index < 0 || index >= texts.length) return `pos ${position}`;
  const raw = texts[index];
  const text = raw === null || raw === undefined ? '' : String(raw).trim();
  return text || `#${ids[index]}`;
}

async function loadModels() {
  const select = $('#js-model');
  if (!select) return;
  try {
    const payload = await api('/api/models');
    const items = (payload.items || []).filter((item) => item && item.id);
    select.replaceChildren();
    if (!items.length) {
      select.append(el('option', { value: '', text: 'No export found under exports/' }));
      select.disabled = true;
      setText('#js-model-note', 'Put a model folder under exports/ to capture it.');
      $('#js-model-note').hidden = false;
      return;
    }
    for (const item of items) {
      const option = el('option', { value: item.id });
      const label = item.label || item.folder || item.id;
      // An export without a recorded hash is still selectable: the server
      // decides, and it explains the refusal in the error event. Disabling it
      // here would hide the 154M development checkpoints even from an owner
      // who set TRAINWEBSITE_ALLOW_UNVERIFIED=1.
      option.textContent =
        item.loadable === false
          ? `${label} — unverified: ${item.verify_reason || 'no recorded hash'}`
          : `${label}${item.untrained ? ' (untrained)' : ''}`;
      select.append(option);
    }
    js.models = items;
    const first = items.find((item) => item.loadable !== false);
    if (first) select.value = first.id;
    updateModelNote();
  } catch (error) {
    select.replaceChildren(el('option', { value: '', text: 'Could not read the model list' }));
    setText('#js-model-note', `Could not read /api/models: ${error.message}`);
    $('#js-model-note').hidden = false;
  }
}

function updateModelNote() {
  const select = $('#js-model');
  const note = $('#js-model-note');
  if (!select || !note) return;
  const item = (js.models || []).find((entry) => entry.id === select.value);
  if (!item) {
    note.hidden = true;
    return;
  }
  const parts = [];
  if (item.params) parts.push(`${Number(item.params).toLocaleString()} parameters`);
  if (item.layers) parts.push(`${item.layers} layers`);
  if (item.untrained) parts.push('untrained export: the lens shows an untrained model');
  if (item.loadable === false) {
    parts.push(
      `unverified (${item.verify_reason || 'no recorded hash'}): the capture is refused ` +
        'unless the console runs with TRAINWEBSITE_ALLOW_UNVERIFIED=1',
    );
  }
  note.textContent = parts.join(' · ');
  note.hidden = !parts.length;
}

async function startJob(options = {}) {
  clearError();
  const select = $('#js-model');
  const prompt = $('#js-prompt') ? $('#js-prompt').value.trim() : '';
  if (!select || !select.value) {
    showError('Pick a model first.');
    return;
  }
  if (!prompt) {
    showError('Type a prompt first.');
    return;
  }
  // An empty box means "use the default"; a typed 0 is sent as 0 so the route
  // can refuse it with 422 instead of silently using 5.
  const topkRaw = $('#js-topk').value.trim();
  const body = {
    model: select.value,
    prompt,
    layers: numberList($('#js-layers').value),
    positions: numberList($('#js-positions').value),
    top_k: topkRaw === '' ? 5 : Number(topkRaw),
    target_token: (numberList($('#js-target').value) || [])[0],
    steer: options.steer || false,
  };
  const run = $('#js-run');
  const steerRun = $('#js-steer-run');
  if (run) run.disabled = true;
  if (steerRun) steerRun.disabled = true;
  try {
    const payload = await api('/api/internals/jspace/capture', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'X-TrainWebsite': '1' },
      body: JSON.stringify(body),
    });
    openEvents(payload.job_id, options.steer ? 'steer' : 'capture');
  } catch (error) {
    if (run) run.disabled = false;
    if (steerRun) steerRun.disabled = false;
    showError(`Could not start the capture: ${error.message}`);
    setProgress('Capture did not start.');
  }
}

function openEvents(jobId, mode, live = true) {
  closeEvents();
  js.jobId = jobId;
  js.mode = mode;
  js.live = Boolean(live);
  js.startedAt = Date.now();
  resetCapture();
  const source = new EventSource(
    `/api/internals/jspace/jobs/${encodeURIComponent(jobId)}/events`,
  );
  js.source = source;
  for (const name of JS_EVENTS) {
    source.addEventListener(name, (event) => handleEvent(name, event));
  }
  source.onerror = () => {
    // EventSource retries by itself; the job state is the truth.
    if (js.source === source) setProgress('The event stream dropped; reconnecting…');
  };
  const stop = $('#js-stop');
  if (stop) {
    stop.hidden = false;
    stop.disabled = false;
    // A replayed capture is finished: its stop button only detaches.
    stop.textContent = js.live ? 'Stop capture' : 'Stop watching';
  }
  setProgress(mode === 'steer' ? 'Steering capture started…' : 'Capture started…');
  startTimer();
  updateExportButtons();
}

function handleEvent(name, event) {
  let data;
  try {
    data = JSON.parse(event.data);
  } catch {
    return;
  }
  if (!data || typeof data !== 'object') return;
  if (name === 'status') {
    setProgress(data.text || data.stage || 'working');
  } else if (name === 'meta') {
    js.meta = data;
    renderMeta(data);
    renderGrid();
  } else if (name === 'layer') {
    js.layers.set(Number(data.layer), data);
    renderGrid();
    const total = js.meta && js.meta.layers ? js.meta.layers.length : '?';
    setProgress(`Layer ${data.layer} read (${js.layers.size} of ${total}).`);
  } else if (name === 'final') {
    js.final = data;
    renderGrid();
  } else if (name === 'jacobian') {
    js.jacobian = data;
    renderJacobian();
  } else if (name === 'stage') {
    setProgress(`Steering: ${data.stage} pass.`);
  } else if (name === 'intervention') {
    if (data.control) js.control = data;
    else js.steer = data;
    renderSteer();
  } else if (name === 'control') {
    js.comparison = data.comparison || null;
    renderSteer();
  } else if (name === 'done') {
    finishJob(data);
  } else if (name === 'error') {
    failJob(data);
  }
}

function finishJob(data) {
  closeEvents();
  const stop = $('#js-stop');
  if (stop) stop.hidden = true;
  const run = $('#js-run');
  const steerRun = $('#js-steer-run');
  if (run) run.disabled = false;
  if (steerRun) steerRun.disabled = false;
  const seconds = Number(data.elapsed_s || 0);
  const total = js.meta && js.meta.layers ? js.meta.layers.length : js.layers.size;
  setText('#js-progress-meta', `${seconds.toFixed(1)} s · ${js.layers.size}/${total} layers`);
  setProgress(
    js.mode === 'steer'
      ? `Steering capture finished in ${seconds.toFixed(1)} s. Check restored and the control below.`
      : `Capture finished in ${seconds.toFixed(1)} s. Click a cell to inspect it.`,
  );
  js.live = false;
  void fillFromJob();
  updateExportButtons();
  void loadHistory();
  // The watcher records the final state a moment after the last event, so one
  // more read a second later shows "completed" instead of "running".
  setTimeout(() => void loadHistory(), 1500);
}

function failJob(data) {
  closeEvents();
  js.live = false;
  const stop = $('#js-stop');
  if (stop) stop.hidden = true;
  const run = $('#js-run');
  const steerRun = $('#js-steer-run');
  if (run) run.disabled = false;
  if (steerRun) steerRun.disabled = false;
  setProgress('Capture failed.');
  showError(`Capture failed: ${data.message || 'unknown error'}`);
  updateExportButtons();
  void loadHistory();
}

async function fillFromJob() {
  if (!js.jobId) return;
  try {
    const payload = await api(`/api/internals/jspace/jobs/${encodeURIComponent(js.jobId)}`);
    const result = payload.result;
    // Only a capture with a result can be exported; the button says so.
    js.hasResult = Boolean(result);
    updateExportButtons();
    if (!result) return;
    if (!js.layers.size && result.lens && result.lens.layers) {
      for (const [layer, value] of Object.entries(result.lens.layers)) {
        js.layers.set(Number(layer), value);
      }
      js.final = {
        final_top1: result.lens.final_top1,
        final_top1_text: result.lens.final_top1_text,
      };
      renderGrid();
    }
    if (!js.jacobian && result.jacobian) {
      js.jacobian = result.jacobian;
      renderJacobian();
    }
    if (!js.steer && result.steer) {
      js.steer = result.steer;
      js.control = result.control || null;
      js.comparison = result.comparison || null;
      renderSteer();
    }
  } catch {
    // The stream is the main path; a failed second read changes nothing.
  }
}

function resetCapture() {
  js.hasResult = false;
  updateExportButtons();
  js.meta = null;
  js.layers = new Map();
  js.final = null;
  js.jacobian = null;
  js.steer = null;
  js.control = null;
  js.comparison = null;
  js.selected = { layer: null, position: null };
  const precision = $('#js-precision');
  if (precision) precision.hidden = true;
  const warning = $('#js-warning');
  if (warning) {
    warning.hidden = true;
    warning.textContent = '';
  }
  setText('#js-progress-meta', '');
  renderGrid();
  renderJacobian();
  renderSteer();
  renderCell();
}

function renderMeta(meta) {
  const precision = $('#js-precision');
  if (precision) {
    precision.hidden = false;
    precision.textContent = `precision · ${meta.precision || 'unknown'} (${meta.dtype || '?'})`;
    precision.classList.toggle('warn', Boolean(meta.warning));
  }
  const hash = $('#js-model-hash');
  if (hash) {
    const short = meta.model_hash ? String(meta.model_hash).slice(0, 12) : 'no hash';
    hash.hidden = false;
    hash.textContent = `${meta.model_folder || meta.model || 'model'} · ${short}`;
  }
  // Every number on this tab carries the model folder and the input hash.
  const inputHash = $('#js-input-hash');
  if (inputHash) {
    inputHash.hidden = false;
    inputHash.textContent = `input · ${String(meta.prompt_sha256 || '').slice(0, 12) || 'no hash'}`;
  }
  const warning = $('#js-warning');
  if (warning) {
    warning.hidden = !meta.warning;
    warning.textContent = meta.warning || '';
  }
  const truncated = $('#js-truncated');
  if (truncated) {
    truncated.hidden = !meta.prompt_truncated;
    if (meta.prompt_truncated) {
      truncated.textContent = 'The prompt was longer than 512 tokens, so only its last 512 tokens were captured.';
    }
  }
  setText(
    '#js-grid-meta',
    `${meta.tokens} tokens · ${(meta.layers || []).length} layers · ` +
      `${(meta.positions || []).length} positions · top-${meta.top_k} · vocab ${meta.vocab_size}`,
  );
  const steerRun = $('#js-steer-run');
  if (steerRun) steerRun.disabled = false;
}

function renderGrid() {
  const head = $('#js-grid-head');
  const body = $('#js-grid-body');
  if (!head || !body) return;
  head.replaceChildren();
  body.replaceChildren();
  const meta = js.meta;
  if (!meta) {
    head.append(el('tr', {}, [el('th', { class: 'js-rowhead', text: 'layer' })]));
    body.append(
      el('tr', {}, [
        el('td', {
          class: 'js-placeholder',
          text: 'The grid fills as the capture streams one layer at a time.',
        }),
      ]),
    );
    return;
  }
  const positions = (meta.positions || []).map(Number);
  const layers = (meta.layers || []).map(Number).sort((a, b) => a - b);
  const header = el('tr', {}, [el('th', { class: 'js-rowhead', text: 'layer' })]);
  for (const position of positions) {
    header.append(
      el('th', { class: 'js-colhead', title: `position ${position}` }, [
        el('span', { class: 'js-token', text: clip(tokenForPosition(meta, position), 12) }),
        el('span', { class: 'js-pos', text: String(position) }),
      ]),
    );
  }
  head.append(header);
  for (const layer of layers) {
    const data = js.layers.get(layer);
    const row = el('tr');
    row.append(el('th', { class: 'js-rowhead', text: `L${layer}` }));
    positions.forEach((position, index) => row.append(cellFor(layer, position, data, index)));
    body.append(row);
  }
  if (js.final) {
    const row = el('tr', { class: 'js-final' });
    row.append(el('th', { class: 'js-rowhead', text: 'final' }));
    positions.forEach((position, index) => {
      const ids = js.final.final_top1 || [];
      const texts = js.final.final_top1_text || [];
      const text = texts[index] !== null && texts[index] !== undefined ? texts[index] : `#${ids[index]}`;
      row.append(
        el('td', { class: 'js-cell js-final-cell', title: `final top-1 at position ${position}` }, [
          el('span', { class: 'js-cell-text', text: clip(String(text).trim() || `#${ids[index]}`, 12) }),
        ]),
      );
    });
    body.append(row);
  }
}

function cellFor(layer, position, data, index) {
  if (!data) {
    const pending = el('button', { class: 'js-cell js-pending', type: 'button', text: '·' });
    pending.disabled = true;
    return el('td', {}, [pending]);
  }
  const ids = data.top1 || [];
  const texts = data.top1_text || [];
  const raw = texts[index] !== null && texts[index] !== undefined ? texts[index] : `#${ids[index]}`;
  const confidence = Number((data.confidence || [])[index] || 0);
  const cell = el('button', {
    class: 'js-cell',
    type: 'button',
    title: `layer ${layer} · position ${position} · p=${confidence.toFixed(3)}`,
  });
  cell.style.background = confidenceColor(confidence);
  cell.append(el('span', { class: 'js-cell-text', text: clip(String(raw).trim() || `#${ids[index]}`, 12) }));
  cell.append(el('span', { class: 'js-conf', text: confidence.toFixed(2) }));
  if (Number(js.selected.layer) === Number(layer) && Number(js.selected.position) === Number(position)) {
    cell.classList.add('sel');
  }
  cell.addEventListener('click', () => selectCell(layer, position));
  return el('td', {}, [cell]);
}

function selectCell(layer, position) {
  js.selected = { layer, position };
  renderGrid();
  renderCell();
  const steerLayer = $('#js-steer-layer');
  if (steerLayer) steerLayer.value = String(layer);
  const note = $('#js-jac-note');
  if (note) {
    const row = js.jacobian;
    if (row && Number(row.layer) !== Number(layer)) {
      note.textContent = `The chart shows the one row recorded at layer ${row.layer}. Steer at this layer to record a row here.`;
      note.hidden = false;
    } else {
      note.hidden = true;
    }
  }
}

function renderCell() {
  const box = $('#js-cell');
  if (!box) return;
  const { layer, position } = js.selected;
  if (layer === null || position === null) {
    box.replaceChildren(el('div', { class: 'empty small', text: 'No cell selected.' }));
    return;
  }
  const meta = js.meta || {};
  const positions = (meta.positions || []).map(Number);
  const index = positions.indexOf(Number(position));
  const data = js.layers.get(Number(layer));
  box.replaceChildren();
  const facts = el('dl', { class: 'int-kv' });
  const add = (key, value) => {
    facts.append(el('dt', { text: key }));
    facts.append(el('dd', { class: 'mono', text: String(value) }));
  };
  add('layer', layer);
  add('position', position);
  add('token', tokenForPosition(meta, position));
  if (data && index >= 0) {
    const ids = data.top1 || [];
    const texts = data.top1_text || [];
    add('top-1', texts[index] !== null && texts[index] !== undefined ? texts[index] : `#${ids[index]}`);
    add('confidence', Number((data.confidence || [])[index] || 0).toFixed(3));
    add('KL to final', Number((data.kl_to_final || [])[index] || 0).toFixed(3));
    add('entropy', Number((data.entropy || [])[index] || 0).toFixed(3));
  }
  box.append(facts);
  if (data && index >= 0 && data.topk) {
    box.append(el('h4', { class: 'int-sub', text: 'top-k tokens' }));
    const list = el('div', { class: 'int-list' });
    for (const id of data.topk[index] || []) {
      list.append(el('div', { class: 'int-item mono small', text: `#${id}` }));
    }
    box.append(list);
  }
}

function renderJacobian() {
  const row = js.jacobian;
  const badge = $('#js-jac-layer');
  const meta = $('#js-jac-meta');
  const sub = $('#js-jac-sub');
  if (!row) {
    if (badge) badge.hidden = true;
    setText('#js-jac-meta', 'No row yet.');
    setText('#js-jac-sub', 'one exact autograd row');
    drawBars();
    return;
  }
  if (badge) {
    badge.hidden = false;
    badge.textContent = `L${row.layer}`;
  }
  if (sub) sub.textContent = `position ${row.position} · target token #${row.target_token}`;
  if (meta) {
    meta.textContent =
      `|grad| ${Number(row.gradient_norm).toFixed(4)} · ` +
      `shape ${(row.gradient_shape || []).join('×')} · ${row.method}`;
  }
  const steerLayer = $('#js-steer-layer');
  if (steerLayer && !steerLayer.value) steerLayer.value = String(row.layer);
  drawBars();
}

function drawBars() {
  const canvas = $('#js-jac-chart');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const width = canvas.clientWidth || 300;
  const height = 180;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);
  const dims = (js.jacobian && js.jacobian.top_dimensions) || [];
  if (!dims.length) {
    ctx.fillStyle = '#8b97a6';
    ctx.font = '11px system-ui, sans-serif';
    ctx.fillText('No Jacobian row yet.', 8, 22);
    return;
  }
  const top = Math.max(...dims.map((dim) => Math.abs(Number(dim.value) || 0)), 1e-9);
  const zero = Math.round(height / 2);
  const slot = width / dims.length;
  const barWidth = Math.max(8, Math.min(34, slot * 0.62));
  ctx.strokeStyle = '#232b34';
  ctx.beginPath();
  ctx.moveTo(0, zero);
  ctx.lineTo(width, zero);
  ctx.stroke();
  dims.forEach((dim, index) => {
    const value = Number(dim.value) || 0;
    const bar = (Math.abs(value) / top) * (height / 2 - 30);
    const x = index * slot + (slot - barWidth) / 2;
    ctx.fillStyle = value >= 0 ? '#4cc2ff' : '#f85149';
    ctx.fillRect(x, value >= 0 ? zero - bar : zero, barWidth, Math.max(1, bar));
    ctx.textAlign = 'center';
    ctx.fillStyle = '#8b97a6';
    ctx.font = '9px ui-monospace, monospace';
    ctx.fillText(String(dim.index), x + barWidth / 2, height - 4);
    ctx.fillStyle = value >= 0 ? '#9fd8ff' : '#ffb3ad';
    ctx.fillText(value.toFixed(3), x + barWidth / 2, value >= 0 ? zero - bar - 5 : zero + bar + 11);
  });
  ctx.textAlign = 'start';
}

function renderSteer() {
  const box = $('#js-steer-table');
  if (!box) return;
  const steered = js.steer;
  if (!steered) {
    box.replaceChildren(el('div', { class: 'empty small', text: 'No steering run yet.' }));
    return;
  }
  const control = js.control;
  const comparison = js.comparison;
  box.replaceChildren();
  const table = el('dl', { class: 'int-kv' });
  const add = (key, value) => {
    table.append(el('dt', { text: key }));
    table.append(el('dd', { class: 'mono', text: String(value) }));
  };
  add('layer', steered.layer);
  add('scale', steered.scale);
  add('baseline top-1', `#${steered.baseline_top1}`);
  add('steered top-1', `#${steered.intervened_top1}`);
  add('restored top-1', `#${steered.restored_top1}`);
  add('target delta', Number(steered.target_delta || 0).toFixed(4));
  add('delta norm', Number(steered.delta_norm || 0).toFixed(4));
  add('changed', steered.changed ? 'yes' : 'no');
  add('restored', steered.restored ? 'yes' : 'no');
  if (control) {
    add('control shift', `#${control.baseline_top1} → #${control.intervened_top1}`);
    add('control delta', Number(control.target_delta || 0).toFixed(4));
  }
  if (comparison) {
    add('excess', Number(comparison.excess || 0).toFixed(4));
    add('ratio', comparison.ratio === null || comparison.ratio === undefined ? 'n/a' : Number(comparison.ratio).toFixed(3));
  }
  box.append(table);
  if (!steered.restored) {
    box.append(el('p', { class: 'warn-inline', text: 'The model did not return to its baseline. Do not trust this steered result.' }));
  }
  box.append(
    el('p', {
      class: 'hint',
      text: 'Restored is a numerical check (allclose at 1e-5) on a re-run without the patch.',
    }),
  );
}

function startTimer() {
  stopTimer();
  js.timer = window.setInterval(() => {
    if (!js.startedAt) return;
    const seconds = (Date.now() - js.startedAt) / 1000;
    const total = js.meta && js.meta.layers ? js.meta.layers.length : null;
    setText(
      '#js-progress-meta',
      total ? `${seconds.toFixed(1)} s · ${js.layers.size}/${total} layers` : `${seconds.toFixed(1)} s`,
    );
  }, 500);
}

function stopTimer() {
  if (js.timer) {
    window.clearInterval(js.timer);
    js.timer = null;
  }
}

function closeEvents() {
  if (js.source) {
    js.source.close();
    js.source = null;
  }
  stopTimer();
}

function stopWatching() {
  closeEvents();
  const stop = $('#js-stop');
  if (stop) stop.hidden = true;
  const run = $('#js-run');
  const steerRun = $('#js-steer-run');
  if (run) run.disabled = false;
  if (steerRun) steerRun.disabled = false;
  setProgress('Stopped watching. The capture keeps running and its events are kept.');
}

/* The stop button is destructive only while a capture this page started is
 * running. A replayed capture has no process left to stop, so it detaches. */
async function cancelCapture() {
  const jobId = js.jobId;
  if (!jobId || !js.live) {
    stopWatching();
    return;
  }
  const stop = $('#js-stop');
  if (stop) {
    stop.disabled = true;
    stop.textContent = 'Stopping…';
  }
  let failure = '';
  try {
    await api(`/api/internals/jspace/jobs/${encodeURIComponent(jobId)}/cancel`, {
      method: 'POST',
      headers: { 'X-TrainWebsite': '1' },
    });
  } catch (error) {
    failure = error.message;
  } finally {
    closeEvents();
    js.live = false;
    js.jobId = null;
    resetCapture();
    if (stop) {
      stop.disabled = false;
      stop.hidden = true;
      stop.textContent = 'Stop capture';
    }
    const run = $('#js-run');
    if (run) run.disabled = false;
    const steerRun = $('#js-steer-run');
    if (steerRun) steerRun.disabled = false;
    updateExportButtons();
    void loadHistory();
  }
  if (failure) {
    showError(`Could not stop the capture: ${failure}`);
    setProgress('The capture may still be running.');
    return;
  }
  showError('');
  setProgress('Capture stopped. Its folder was removed, so nothing is left behind.');
}

/* ------------------------------------------------------------ export buttons */

function download(url) {
  // An anchor with the server's filename; no fetch, so a big file is streamed.
  const link = document.createElement('a');
  link.href = url;
  link.rel = 'noopener';
  document.body.append(link);
  link.click();
  link.remove();
}

function updateExportButtons() {
  const jsExport = $('#js-export');
  if (jsExport) jsExport.disabled = !(js.jobId && js.hasResult);
  const ragExport = $('#rag-export');
  if (ragExport) ragExport.disabled = !(rag.payload && rag.payload.trace_id);
  const ragCancel = $('#rag-cancel');
  if (ragCancel) ragCancel.disabled = !rag.busy;
}

function wireJspace() {
  const select = $('#js-model');
  if (select) select.addEventListener('change', updateModelNote);
  const run = $('#js-run');
  if (run) run.addEventListener('click', () => void startJob());
  const steerRun = $('#js-steer-run');
  if (steerRun) {
    steerRun.addEventListener('click', () => {
      const layer = Number($('#js-steer-layer').value);
      const scale = Number($('#js-steer-scale').value);
      if (!Number.isInteger(layer) || layer < 0) {
        showError('Set a layer to steer. Click a cell in the grid to pick one.');
        return;
      }
      void startJob({ steer: { layer, scale } });
    });
  }
  const range = $('#js-steer-scale');
  if (range) {
    range.addEventListener('input', () => {
      setText('#js-steer-scale-label', Number(range.value).toFixed(1));
    });
  }
  const stop = $('#js-stop');
  if (stop) {
    stop.addEventListener('click', () => {
      if (js.live) void cancelCapture();
      else stopWatching();
    });
  }
  const exportButton = $('#js-export');
  if (exportButton) {
    exportButton.addEventListener('click', () => {
      if (!js.jobId || !js.hasResult) return;
      download(`/api/internals/jspace/jobs/${encodeURIComponent(js.jobId)}/export`);
    });
  }
  renderGrid();
  renderJacobian();
  renderSteer();
  renderCell();
}

/* --------------------------------------------------------------- Graph RAG */

const rag = state.rag;

function ragError(message) {
  const box = $('#rag-error');
  if (!box) return;
  box.textContent = message || '';
  box.hidden = !message;
}

function channelList(channels) {
  const list = Array.from(channels || []).filter(Boolean);
  return list.length ? list.join(' + ') : 'no channel';
}

function ragBadge(text, kind) {
  return el('span', { class: `badge ${kind || 'neutral'}`, text: String(text) });
}

function hopBadge(hop) {
  const value = Number(hop);
  if (!Number.isFinite(value)) return null;
  return el('span', { class: value ? 'rag-hop' : 'rag-hop hop0', text: `hop ${value}` });
}

function renderSeeds(payload) {
  const box = $('#rag-seeds');
  if (!box) return;
  const seeds = payload.seeds || [];
  const used = seeds.filter((seed) => seed.used).length;
  setText(
    '#rag-seeds-sub',
    seeds.length
      ? `${seeds.length} records, ${used} used as seeds`
      : 'records the search returned',
  );
  box.replaceChildren();
  if (!seeds.length) {
    box.append(el('div', { class: 'empty small', text: 'The search returned no records for this question.' }));
    return;
  }
  for (const seed of seeds) {
    const card = el('div', { class: seed.used ? 'rag-seed' : 'rag-seed unused' });
    const head = el('div', { class: 'rag-seed-head' });
    head.append(el('span', { text: `#${seed.position}` }));
    head.append(el('span', { text: seed.kind || 'record' }));
    head.append(el('span', { text: `score ${Number(seed.score || 0).toFixed(4)}` }));
    head.append(el('span', { text: channelList(seed.channels) }));
    if (seed.used) head.append(ragBadge('seed', 'done'));
    card.append(head);
    card.append(el('div', { class: 'rag-seed-excerpt', text: seed.excerpt || '' }));
    const foot = el('div', { class: 'rag-seed-head' });
    foot.append(el('span', { text: seed.record_id }));
    foot.append(el('span', { text: `conf ${Number(seed.confidence || 0).toFixed(2)}` }));
    card.append(foot);
    box.append(card);
  }
}

function syncRagReasonField() {
  const budget = $('#rag-budget');
  const field = $('#rag-reason-field');
  if (budget && field) field.hidden = budget.value !== 'deep';
}

function renderSeedNodes(payload) {
  const box = $('#rag-seed-nodes');
  if (!box) return;
  const nodes = payload.seed_nodes || [];
  const named = nodes.filter((node) => node.how === 'query').length;
  setText(
    '#rag-seed-nodes-sub',
    nodes.length
      ? `${nodes.length} nodes · ${named} named in the question`
      : 'the nodes the walk started from',
  );
  box.replaceChildren();
  if (!nodes.length) {
    box.append(el('div', { class: 'empty small', text: 'No seed node: the walk had no start.' }));
    return;
  }
  for (const node of nodes) {
    const card = el('div', { class: 'rag-seed' });
    const head = el('div', { class: 'rag-seed-head' });
    head.append(el('span', { class: 'rag-node-name', text: node.name || node.id }));
    head.append(el('span', { text: node.type || 'node' }));
    head.append(el('span', { text: `conf ${Number(node.confidence || 0).toFixed(2)}` }));
    head.append(
      ragBadge(
        node.how === 'query' ? 'from the question' : 'from a record',
        node.how === 'query' ? 'warn' : 'neutral',
      ),
    );
    card.append(head);
    card.append(el('div', { class: 'rag-seed-head', text: node.source_record || node.id }));
    box.append(card);
  }
}

function renderWalk(payload) {
  const box = $('#rag-walk');
  if (!box) return;
  const walk = payload.walk || {};
  setText(
    '#rag-walk-sub',
    `${walk.seed_count || 0} seed nodes · ${walk.nodes || 0} nodes · ${walk.edges || 0} edges in ${walk.max_hops || 0} hops`,
  );
  box.replaceChildren();
  const items = walk.graph_items || [];
  const unplaced = walk.items_unplaced || [];
  if (!items.length && !unplaced.length) {
    box.append(el('div', { class: 'empty small', text: 'The walk produced no item: the seeds name no nodes with a raw source.' }));
    return;
  }
  for (const item of items) {
    const card = el('div', { class: 'rag-seed' });
    const head = el('div', { class: 'rag-seed-head' });
    const hop = hopBadge(item.hop);
    if (hop) head.append(hop);
    head.append(el('span', { text: item.kind || 'graph' }));
    if (item.relation) head.append(el('span', { text: item.relation }));
    head.append(el('span', { text: `conf ${Number(item.confidence || 0).toFixed(2)}` }));
    card.append(head);
    card.append(el('div', { class: 'rag-seed-excerpt mono', text: item.quote || '' }));
    const foot = el('div', { class: 'rag-seed-head' });
    foot.append(el('span', { text: (item.source_ids || []).length ? `sources ${item.source_ids.length}` : 'no source' }));
    card.append(foot);
    box.append(card);
  }
  if (unplaced.length) {
    box.append(
      el('p', {
        class: 'hint',
        text: `${unplaced.length} more graph item(s) were found but did not fit the token budget.`,
      }),
    );
  }
}

function renderItems(payload) {
  const box = $('#rag-items');
  if (!box) return;
  const pack = payload.pack || {};
  const items = payload.items || [];
  const total = Number(payload.items_total || pack.items || items.length);
  const shown = payload.items_truncated
    ? `showing ${items.length} of ${total} items`
    : `${items.length} item${items.length === 1 ? '' : 's'}`;
  setText('#rag-items-sub', `${shown} · ${pack.tokens || 0} of ${pack.max_tokens || 0} tokens`);
  const badge = $('#rag-pack-badge');
  if (badge) {
    const short = pack.stopped_short;
    badge.textContent = short ? `stopped short: ${short.reason}` : `conf ${Number(pack.confidence || 0).toFixed(2)}`;
    badge.className = `badge ${short ? 'warn' : 'ok'}`;
    badge.hidden = false;
  }
  box.replaceChildren();
  if (!items.length) {
    box.append(el('div', { class: 'empty small', text: 'The pack is empty.' }));
    return;
  }
  for (const item of items) {
    const card = el('div', { class: item.graph ? 'rag-item graph' : 'rag-item' });
    const head = el('div', { class: 'rag-item-head' });
    head.append(el('span', { class: 'rag-item-index', text: `#${item.index}` }));
    head.append(el('span', { class: 'mono', text: item.kind || 'item' }));
    if (item.graph) head.append(ragBadge('graph', 'done'));
    head.append(el('span', { class: 'rag-item-index', text: channelList(item.channels) }));
    head.append(el('span', { class: 'rag-item-index', text: `conf ${Number(item.confidence || 0).toFixed(2)}` }));
    if (item.truncated) head.append(ragBadge('truncated', 'warn'));
    card.append(head);
    card.append(el('div', { class: 'rag-item-quote', text: item.quote || '' }));
    if (item.summary) card.append(el('div', { class: 'rag-item-quote', text: item.summary }));
    const foot = el('div', { class: 'rag-item-foot' });
    foot.append(el('span', { text: item.record_id }));
    if ((item.source_ids || []).length) {
      foot.append(el('span', { text: `${item.source_ids.length} source(s)` }));
    }
    card.append(foot);
    box.append(card);
  }
}

function renderTimings(payload) {
  const box = $('#rag-timings');
  if (!box) return;
  box.replaceChildren();
  const timings = payload.timings_ms || {};
  const caps = payload.caps || {};
  const store = payload.store || {};
  const channels = payload.channels || {};
  const add = (key, value) => {
    box.append(el('dt', { text: key }));
    box.append(el('dd', { class: 'mono', text: String(value) }));
  };
  const ms = (value) =>
    value === undefined || value === null ? '—' : `${Number(value).toFixed(1)} ms`;
  const cap = (value) => (value === undefined || value === null ? '—' : value);
  add('search', ms(timings.search));
  add('two-hop walk', ms(timings.graph));
  add('pack', ms(timings.pack));
  add('retrieve', ms(timings.retrieve));
  add('store copy', ms(timings.copy));
  add('total', ms(timings.total));
  add(
    'caps',
    `${cap(caps.hits)} hits · ${cap(caps.seeds)} seeds · ${cap(caps.graph_items)} graph items · ${cap(caps.graph_hops)} hops`,
  );
  add('trace', `${payload.trace_id} · ${clock(payload.taken_at)}`);
  add('copy source', `${store.path || 'store'} · ${bytes(store.bytes)}`);
  add('embedder', `${channels.embedder || '—'} (${channels.dim || 0} dim)`);
  setText(
    '#rag-persisted',
    payload.persisted
      ? 'A pack row was written to the live store.'
      : payload.copy_kept
        ? `The live store was not written. This trace kept its copy at data/internals/traces/${payload.trace_id}/store.`
        : 'The live store was not written; the trace ran on a throwaway copy and the copy was deleted.',
  );
  const warn = $('#rag-warnings');
  if (warn) {
    const list = payload.warnings || [];
    warn.textContent = list.length ? list.join(' ') : '';
    warn.hidden = !list.length;
  }
}

function renderRag(payload, options = {}) {
  if (!payload) return;
  rag.payload = payload;
  rag.loaded = true;
  // A restored trace must not sit under a different question, so the form is
  // filled from the payload only when the payload came from /latest. After a
  // run the form already holds what was asked.
  if (options.restoreInputs) {
    const query = $('#rag-query');
    if (query && typeof payload.query === 'string') query.value = payload.query;
    const budget = $('#rag-budget');
    if (budget && payload.budget) {
      const known = Array.from(budget.options).some((option) => option.value === payload.budget);
      if (known) budget.value = payload.budget;
    }
    syncRagReasonField();
  }
  const pack = payload.pack || {};
  const channels = payload.channels || {};
  const used = Array.from(new Set((payload.items || []).flatMap((item) => item.channels || []))).sort();
  const items = Number(pack.items || 0);
  const channelText =
    used.length === 1 && used[0] === 'lexical'
      ? 'lexical only'
      : used.length
        ? channelList(used)
        : 'no channel';
  setText(
    '#rag-summary',
    `${items} item${items === 1 ? '' : 's'} in ${pack.tokens || 0} of ${pack.max_tokens || 0} tokens, ` +
      `${pack.graph_items || 0} from the graph, ${channelText}.`,
  );
  const notes = $('#rag-channels');
  if (notes) {
    notes.textContent = channels.note || '';
    notes.hidden = !channels.note;
  }
  const prompt = $('#rag-prompt');
  if (prompt) prompt.textContent = payload.prompt_block || '';
  setText('#rag-prompt-sub', `${(payload.prompt_block || '').length.toLocaleString()} characters, untrusted`);
  renderSeeds(payload);
  renderSeedNodes(payload);
  renderWalk(payload);
  renderItems(payload);
  renderTimings(payload);
  updateExportButtons();
}

async function loadRagLatest() {
  try {
    const body = await api('/api/internals/rag/latest');
    if (body && body.trace) {
      renderRag(body.trace, { restoreInputs: true });
    } else {
      setText('#rag-summary', 'No trace yet. Ask a question and press Run trace.');
      rag.loaded = true;
    }
  } catch (error) {
    // A missing record is not an error worth a banner: the tab starts empty and
    // the next visit tries again (loaded stays false).
    setText('#rag-summary', 'No trace yet. Ask a question and press Run trace.');
  }
}

async function runRagTrace() {
  if (rag.busy) return;
  ragError('');
  const query = ($('#rag-query').value || '').trim();
  if (!query) {
    ragError('Type a question first.');
    return;
  }
  const budget = $('#rag-budget').value || 'standard';
  const body = { query, budget };
  const rawTokens = ($('#rag-maxtokens').value || '').trim();
  if (rawTokens) {
    const value = Number(rawTokens);
    if (!Number.isFinite(value) || value < 256) {
      ragError('Max tokens must be 256 or more, or empty for the budget default.');
      return;
    }
    body.max_tokens = Math.trunc(value);
  }
  if (budget === 'deep') {
    const reason = ($('#rag-reason-input').value || '').trim();
    if (reason) body.reason = reason;
  }
  const run = $('#rag-run');
  const controller = new AbortController();
  rag.busy = true;
  rag.controller = controller;
  if (run) run.disabled = true;
  updateExportButtons();
  setText('#rag-summary', 'Running the retrieve…');
  try {
    const payload = await api('/api/internals/rag/trace', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'X-TrainWebsite': '1' },
      body: JSON.stringify(body),
      signal: controller.signal,
    });
    renderRag(payload);
    void loadHistory();
  } catch (error) {
    if (error && error.name === 'AbortError') {
      setText('#rag-summary', 'Trace cancelled.');
      if (rag.payload) renderRag(rag.payload);
      return;
    }
    ragError(`The trace failed: ${error.message}`);
    if (rag.payload) renderRag(rag.payload);
    else setText('#rag-summary', 'No trace yet. Ask a question and press Run trace.');
  } finally {
    rag.busy = false;
    rag.controller = null;
    if (run) run.disabled = false;
    updateExportButtons();
  }
}

/* A trace takes about 150 ms, so the cancel usually arrives after it finished.
 * It exists for a slow trace: a deep budget on a big store. */
async function cancelTrace() {
  if (!rag.busy) return;
  const button = $('#rag-cancel');
  if (button) button.disabled = true;
  try {
    await api('/api/internals/rag/cancel', { method: 'POST', headers: { 'X-TrainWebsite': '1' } });
  } catch {
    // The abort below is what the page waits for; a failed request changes nothing.
  }
  if (rag.controller) rag.controller.abort();
}

function wireRag() {
  const run = $('#rag-run');
  if (run) run.addEventListener('click', () => void runRagTrace());
  const cancel = $('#rag-cancel');
  if (cancel) cancel.addEventListener('click', () => void cancelTrace());
  const exportButton = $('#rag-export');
  if (exportButton) {
    exportButton.addEventListener('click', () => {
      const id = rag.payload && rag.payload.trace_id;
      if (!id) return;
      download(`/api/internals/rag/trace/${encodeURIComponent(id)}/export`);
    });
  }
  const budget = $('#rag-budget');
  if (budget) {
    budget.addEventListener('change', syncRagReasonField);
    syncRagReasonField();
  }
  const query = $('#rag-query');
  if (query) {
    query.addEventListener('keydown', (event) => {
      if (event.key === 'Enter' && !event.shiftKey) {
        event.preventDefault();
        void runRagTrace();
      }
    });
  }
}

/* ------------------------------------------------------------------ history */

function relativeTime(iso) {
  if (!iso) return '';
  const at = new Date(iso).getTime();
  if (Number.isNaN(at)) return '';
  const seconds = Math.round((Date.now() - at) / 1000);
  if (seconds < 5) return 'just now';
  if (seconds < 60) return `${seconds} s ago`;
  const minutes = Math.round(seconds / 60);
  if (minutes < 60) return `${minutes} min ago`;
  const hours = Math.round(minutes / 60);
  if (hours < 24) return `${hours} h ago`;
  return new Date(at).toLocaleDateString();
}

async function loadHistory() {
  const list = $('#int-history');
  try {
    const body = await api('/api/internals/history');
    history.items = (body && body.items) || [];
    history.loaded = true;
    const note = $('#int-history-note');
    if (note) {
      const text = (body && body.note) || '';
      // The list is held in the server process, not on disk. Say so unless the
      // server's own note already does.
      const restart =
        body && body.restart_loses_it && !/restart/i.test(text) ? ' A server restart empties it.' : '';
      note.textContent = `${text}${restart}`.trim();
      note.hidden = !note.textContent;
    }
    renderHistory();
  } catch (error) {
    if (list) {
      list.replaceChildren(
        el('div', { class: 'empty small', text: `Could not read the history: ${error.message}` }),
      );
    }
  }
}

function renderHistory() {
  const list = $('#int-history');
  if (!list) return;
  list.replaceChildren();
  if (!history.items.length) {
    list.append(el('div', { class: 'empty small', text: 'No capture or trace yet.' }));
    return;
  }
  for (const item of history.items) {
    const kind = item.kind === 'trace' ? 'trace' : 'capture';
    const row = el('button', {
      class: 'int-history-row',
      type: 'button',
      title: item.at ? new Date(item.at).toLocaleString() : '',
    });
    row.append(el('span', { class: `int-history-badge ${kind}`, text: kind }));
    const main = el('span', { class: 'int-history-main' });
    main.append(el('span', { class: 'int-history-label', text: item.label || item.id }));
    const meta = [relativeTime(item.at), item.state].filter(Boolean).join(' · ');
    if (meta) main.append(el('span', { class: 'int-history-meta', text: meta }));
    if (item.summary) {
      main.append(el('span', { class: 'int-history-summary', text: item.summary }));
    }
    row.append(main);
    row.addEventListener('click', () => void openHistory(item));
    list.append(row);
  }
}

async function openHistory(item) {
  if (!item || !item.id) return;
  if (item.kind === 'trace') {
    location.hash = 'rag';
    try {
      const body = await api(`/api/internals/rag/trace/${encodeURIComponent(item.id)}`);
      if (!body || !body.trace) throw new Error('that trace is no longer on disk');
      ragError('');
      // The question and the budget come back with the trace: a reopened view
      // must not sit under a different question.
      renderRag(body.trace, { restoreInputs: true });
    } catch (error) {
      ragError(`Could not open that trace: ${error.message}`);
    }
    return;
  }
  location.hash = 'jspace';
  openCapture(item.id, item.state);
}

async function openCapture(jobId, jobState) {
  const live = jobState === 'starting' || jobState === 'running';
  clearError();
  try {
    // A cancelled capture has no folder, so its event stream would 404 and the
    // page would sit on "reconnecting". Ask for the record first.
    await api(`/api/internals/jspace/jobs/${encodeURIComponent(jobId)}`);
  } catch (error) {
    // A stopped capture has no folder left, and an old one is pruned after 20.
    // Say which, in plain words, instead of showing a bare 404.
    const gone = /404/.test(String(error && error.message));
    showError(
      gone
        ? 'That capture is gone: a stopped capture has its folder removed, and only the last 20 are kept.'
        : `Could not open that capture: ${error.message}`,
    );
    return;
  }
  openEvents(jobId, 'capture', live);
  setProgress(live ? 'Attached to the running capture…' : `Replaying capture ${jobId} from its events…`);
  void fillFromJob();
}

function wireHistory() {
  const refresh = $('#int-history-refresh');
  if (refresh) refresh.addEventListener('click', () => void loadHistory());
}

/* ----------------------------------------------------------------- actions */

async function refreshSnapshot() {
  const button = $('#int-snapshot-refresh');
  if (button) button.disabled = true;
  try {
    await api('/api/internals/snapshot', { method: 'POST', headers: { 'X-TrainWebsite': '1' } });
    clearError();
    await loadStatus();
    await loadGraph();
  } catch (error) {
    showError(`Could not refresh the snapshot: ${error.message}`);
  } finally {
    if (button) button.disabled = false;
  }
}

async function refreshAll() {
  clearError();
  await loadStatus();
  await loadGraph();
}

function clearFilters() {
  const asOf = $('#int-asof');
  if (asOf) asOf.value = '';
  const expired = $('#int-expired');
  if (expired) expired.checked = true;
  state.types = new Set(state.allTypes);
  loadGraph();
}

function wire() {
  for (const name of TABS) {
    const button = $(`#tab-btn-${name}`);
    if (button) button.addEventListener('click', () => { location.hash = name; });
  }
  const refresh = $('#int-refresh');
  if (refresh) refresh.addEventListener('click', () => void refreshAll());
  const snapshot = $('#int-snapshot-refresh');
  if (snapshot) snapshot.addEventListener('click', () => void refreshSnapshot());
  const clear = $('#int-clear');
  if (clear) clear.addEventListener('click', clearFilters);
  const asOf = $('#int-asof');
  if (asOf) asOf.addEventListener('change', () => loadGraph());
  const expired = $('#int-expired');
  if (expired) expired.addEventListener('change', () => loadGraph());
  window.addEventListener('hashchange', applyTab);
  window.addEventListener('resize', () => {
    if (state.cy) {
      state.cy.resize();
    }
    if (state.tab === 'jspace') drawBars();
  });
  wireJspace();
  wireRag();
  wireHistory();
}

wire();
applyTab();
void refreshAll();
void loadModels();
void loadHistory();
