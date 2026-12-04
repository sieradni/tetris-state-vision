'use strict';

/* The review console's page: it draws only what the server read from the stored
   files, and it never invents a value. An unknown cell is drawn as unknown, an
   empty cell as empty, and a recorded review value as a badge outside the read. */

const $ = (id) => document.getElementById(id);

const store = {
  payload: null,
  sessionId: null,
  record: null,
  batch: 0,
  tab: 'state',
  reviewErrors: [],
  reviewPath: null,
  reviewSha: null,
  health: null,
};

function el(tag, props = {}, children = []) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key === 'class') node.className = value;
    else if (key === 'text') node.textContent = value;
    else if (key === 'html') node.innerHTML = value;
    else if (key.startsWith('on') && typeof value === 'function') node.addEventListener(key.slice(2), value);
    else if (value === true) node.setAttribute(key, '');
    else if (value !== false && value !== null && value !== undefined) node.setAttribute(key, value);
  }
  for (const child of [].concat(children)) if (child) node.append(child);
  return node;
}

async function api(path, options) {
  const response = await fetch(path, options);
  let body = null;
  try { body = await response.json(); } catch (error) { body = null; }
  if (!response.ok) {
    const failure = new Error((body && body.detail) || `HTTP ${response.status}`);
    failure.body = body;
    throw failure;
  }
  return body;
}

function setError(id, message) {
  const node = $(id);
  node.hidden = !message;
  node.textContent = message || '';
}

function clone(value) {
  return JSON.parse(JSON.stringify(value));
}

/* The checkpoint is chosen in the page: the artifact the installation carries is
   one choice, and a checkpoint directory is the other, so nothing about it is a
   typed CLI flag. */
function checkpointValue() {
  if ($('checkpoint').value === 'path') return $('checkpoint-path').value.trim();
  return $('checkpoint').value;
}

function showCheckpointField() {
  $('checkpoint-path-field').hidden = $('checkpoint').value !== 'path';
}

/* ---------------------------------------------------------------- startup */

async function init() {
  wire();
  switchTab('state');
  try {
    const health = await api('/api/health');
    store.health = health;
    renderHealth(health);
  } catch (error) {
    $('health').textContent = `console unavailable: ${error.message}`;
    $('health').className = 'status bad';
  }
  try {
    const reference = await api('/api/outcomes');
    renderReference(reference.states);
  } catch (error) {
    $('reference').textContent = error.message;
  }
  const match = window.location.hash.match(/session=([0-9a-f]{16})/);
  if (match) openSession(match[1]);
}

function renderHealth(health) {
  const node = $('health');
  if (health.status === 'ready') {
    node.className = 'status';
    node.replaceChildren(
      el('span', { text: `tool ${health.tool_version} · schema ${health.schema_version}` }),
      el('span', { text: `checkpoint ${health.checkpoint} · ${health.checkpoint_identity
        && health.checkpoint_identity.provenance ? health.checkpoint_identity.provenance : 'unnamed'}` }),
      el('span', { text: `registry ${health.registry} · ${health.targets.length} review targets` }),
    );
  } else {
    node.className = 'status bad';
    node.replaceChildren(
      el('span', { text: 'read unavailable on this installation' }),
      el('span', { text: health.detail || '' }),
    );
  }
}

function wire() {
  $('read').addEventListener('click', readNow);
  $('checkpoint').addEventListener('change', showCheckpointField);
  showCheckpointField();
  $('upload').addEventListener('change', (event) => {
    const file = event.target.files && event.target.files[0];
    if (file) upload(file);
  });
  $('demo').addEventListener('click', demo);
  for (const tab of document.querySelectorAll('.tab')) {
    tab.addEventListener('click', () => switchTab(tab.dataset.tab));
  }
}

function switchTab(name) {
  store.tab = name;
  for (const tab of document.querySelectorAll('.tab')) {
    tab.classList.toggle('active', tab.dataset.tab === name);
  }
  for (const panel of document.querySelectorAll('.tab-panel')) {
    panel.hidden = panel.id !== `tab-${name}`;
  }
}

/* ------------------------------------------------------------------- read */

async function readNow() {
  const inputs = $('inputs').value.split('\n').map((line) => line.trim()).filter(Boolean);
  setError('load-error', null);
  if (!inputs.length) {
    setError('load-error', 'Name at least one image or directory first.');
    return;
  }
  const checkpoint = checkpointValue();
  if (!checkpoint) {
    setError('load-error', 'Name the checkpoint directory, or choose the example artifact.');
    return;
  }
  $('read').disabled = true;
  $('read').textContent = 'Reading…';
  try {
    const payload = await api('/api/read', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        inputs,
        checkpoint,
        threads: Number($('threads').value) || 1,
        solver_hold: $('solver-hold').value || null,
        extra: $('extra').value.trim() || '',
      }),
    });
    accept(payload);
  } catch (error) {
    setError('load-error', error.message);
  } finally {
    $('read').disabled = false;
    $('read').textContent = 'Read';
  }
}

function accept(payload) {
  store.payload = payload;
  store.sessionId = payload.session ? payload.session.id : null;
  const review = payload.review || {};
  store.record = review.record || (payload.skeleton ? clone(payload.skeleton) : null);
  store.reviewPath = review.path || null;
  store.reviewSha = review.sha256 || null;
  store.reviewErrors = [];
  store.batch = 0;
  const restored = payload.session && payload.session.checkpoint;
  if (restored) {
    $('checkpoint').value = restored === 'example' ? 'example' : 'path';
    $('checkpoint-path').value = restored === 'example' ? '' : restored;
    showCheckpointField();
  }
  if (store.sessionId) {
    history.replaceState(null, '', `#session=${store.sessionId}`);
  }
  $('run-meta').textContent = payload.session && payload.session.cached
    ? 'served from the stored session: this image and checkpoint were read before, so no read ran again'
    : '';
  renderAll();
  switchTab('state');
}

async function openSession(sessionId) {
  try {
    const payload = await api(`/api/session/${sessionId}`);
    accept(payload);
  } catch (error) {
    setError('load-error', `could not reload session ${sessionId}: ${error.message}`);
  }
}

async function upload(file) {
  setError('load-error', null);
  $('upload-note').textContent = `uploading ${file.name}…`;
  try {
    const response = await fetch('/api/upload', {
      method: 'POST',
      headers: { 'Content-Type': 'application/octet-stream', 'X-Filename': encodeURIComponent(file.name) },
      body: await file.arrayBuffer(),
    });
    const body = await response.json().catch(() => null);
    if (!response.ok) throw new Error((body && body.detail) || `HTTP ${response.status}`);
    $('inputs').value = body.input;
    $('upload-note').textContent = `stored byte for byte: ${body.name} · ${body.bytes.toLocaleString()} B · sha256 ${body.sha256.slice(0, 16)}…`;
  } catch (error) {
    $('upload-note').textContent = 'the upload was refused.';
    setError('load-error', error.message);
  }
}

async function demo() {
  setError('load-error', null);
  $('demo').disabled = true;
  $('demo').textContent = 'Generating…';
  try {
    const body = await api('/api/demo', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ seed: 20261203 }),
    });
    $('inputs').value = body.input;
    $('upload-note').textContent = `synthetic demo render, seed ${body.seed} — not a real capture. Reading it now.`;
    await readNow();
  } catch (error) {
    setError('load-error', error.message);
  } finally {
    $('demo').disabled = false;
    $('demo').textContent = 'Generate a synthetic demo image';
  }
}

/* ---------------------------------------------------------------- outcome */

function renderAll() {
  $('outcome-panel').hidden = false;
  renderOutcome();
  const payload = store.payload;
  if (!payload || payload.ok === false) {
    $('workspace').hidden = true;
    return;
  }
  $('workspace').hidden = false;
  renderStateMeta();
  renderBatchPickers();
  renderBoard();
  renderQueue();
  renderHold();
  renderLayers();
  renderLattice();
  renderReview();
  renderBatchSummary();
  renderExport();
  renderRecordSummary();
}

function renderOutcome() {
  const payload = store.payload;
  const outcome = payload.outcome || {};
  const node = $('outcome');
  node.className = `outcome ${outcome.source === 'guard' ? 'guard' : `reason-${outcome.reason}`}`;
  const badges = el('div', { class: 'outcome-head' }, [
    el('span', { class: 'exit', text: outcome.exit === null || outcome.exit === undefined ? 'exit —' : `exit ${outcome.exit}` }),
    el('span', { class: 'tag', text: outcome.source === 'guard' ? 'launch guard' : outcome.source === 'console' ? 'console' : 'tool outcome' }),
    el('code', { class: 'reason', text: outcome.reason || '' }),
  ]);
  node.replaceChildren(
    badges,
    el('h3', { text: outcome.title || 'No outcome' }),
    el('p', { class: 'lead', text: outcome.lead || '' }),
    outcome.detail ? el('pre', { class: 'detail', text: outcome.detail }) : null,
    solverReasons(),
    el('p', { class: 'next', text: `Next: ${outcome.next || ''}` }),
  );
  const run = payload.run;
  $('run-meta').textContent = run
    ? `${payload.session && payload.session.cached ? 'cached: no read ran again · ' : ''}${run.seconds} s · receipt ${run.receipt || '—'}`
    : '';
}

function solverReasons() {
  const payload = store.payload;
  const document = payload && payload.document;
  const solver = document && document.solver;
  if (!solver || solver.status !== 'refused' || !solver.reasons) return null;
  return el('div', { class: 'solver' }, [
    el('h4', { text: `Every solver refusal (${solver.reasons.length})` }),
    el('ul', {}, solver.reasons.map((reason) => el('li', { text: reason }))),
  ]);
}

function renderReference(states) {
  const table = el('table', { class: 'reference' }, [
    el('thead', {}, el('tr', {}, [
      el('th', { text: 'exit' }), el('th', { text: 'reason' }),
      el('th', { text: 'state' }), el('th', { text: 'writes a document' }),
    ])),
  ]);
  const body = el('tbody');
  for (const state of states) {
    body.append(el('tr', {}, [
      el('td', { text: String(state.exit) }),
      el('td', {}, el('code', { text: state.reason })),
      el('td', {}, [el('strong', { text: state.title }), el('p', { class: 'hint', text: state.lead })]),
      el('td', { text: state.document ? 'yes' : 'no' }),
    ]));
  }
  table.append(body);
  $('reference').replaceChildren(table);
}

/* ------------------------------------------------------------------ state */

function currentDocument() {
  const payload = store.payload;
  if (!payload || payload.ok === false) return null;
  if (payload.document.mode === 'batch') {
    const record = payload.document.records[store.batch] || {};
    return record.abstentions ? record : null;
  }
  return payload.document;
}

function currentBatchRecord() {
  const payload = store.payload;
  if (!payload || payload.ok === false || payload.document.mode !== 'batch') return null;
  return payload.document.records[store.batch] || null;
}

function currentViewInput() {
  const record = currentBatchRecord();
  return record ? record.input : null;
}

function currentRows() {
  const payload = store.payload;
  if (!payload || !payload.worklist) return [];
  if (payload.worklist.mode === 'batch') {
    return ((payload.worklist.records[store.batch] || {}).rows) || [];
  }
  return payload.worklist.rows || [];
}

function currentInventory() {
  const payload = store.payload;
  if (!payload || !payload.worklist) return {};
  if (payload.worklist.mode === 'batch') {
    return ((payload.worklist.records[store.batch] || {}).inventory) || {};
  }
  return payload.worklist.inventory || {};
}

function renderStateMeta() {
  const document = currentDocument() || (store.payload.document.mode === 'batch' ? null : store.payload.document);
  const pieces = [];
  if (document) {
    pieces.push(`decision ${document.decision}`);
    pieces.push(`reason ${document.reason}`);
    if (document.runtime) {
      pieces.push(`latency ${Number(document.runtime.latency_ms).toLocaleString()} ms`);
      pieces.push(`${document.runtime.threads} thread${document.runtime.threads === 1 ? '' : 's'}`);
      pieces.push(`image ${document.runtime.image_size.join('×')} px`);
    }
    if (document.model_id) pieces.push(`model ${document.model_id.slice(0, 16)}…`);
  } else {
    pieces.push('this input has no board document');
  }
  $('state-meta').textContent = pieces.join(' · ');
}

function renderBatchPickers() {
  const payload = store.payload;
  const containers = [$('batch-tabs'), $('batch-review-tabs')];
  for (const container of containers) container.replaceChildren();
  if (!payload || payload.ok === false || payload.document.mode !== 'batch') return;
  for (const container of containers) {
    const select = el('select', { class: 'batch-select' });
    payload.document.records.forEach((record, index) => {
      const label = record.abstentions
        ? `${index + 1} · ${record.input.split('/').slice(-1)[0]} · ${record.reason}`
        : `${index + 1} · ${record.input.split('/').slice(-1)[0]} · ${record.reason}`;
      select.append(el('option', { value: index, text: label, selected: index === store.batch }));
    });
    select.addEventListener('change', () => {
      store.batch = Number(select.value);
      renderAll();
    });
    container.append(el('label', { class: 'batch-field' }, [
      el('span', { text: `Record ${store.batch + 1} of ${payload.document.records.length}` }),
      select,
    ]));
  }
}

function recordedCells() {
  const marks = new Map();
  if (!store.record) return marks;
  const input = currentViewInput();
  for (const entry of store.record.entries || []) {
    if (!entry.coordinates || entry.coordinates.row === undefined) continue;
    if (input !== null && entry.input && entry.input !== input) continue;
    const key = `${entry.coordinates.row}|${entry.coordinates.column}`;
    const name = entry.abstention;
    const label = name === 'unknown_board_cells'
      ? (entry.value ? 'occ' : 'empty')
      : name === 'hidden_board_cells' ? entry.value : String(entry.value);
    const current = marks.get(key) || [];
    current.push(label);
    marks.set(key, current);
  }
  return marks;
}

function renderBoard() {
  const board = $('board');
  const legend = $('board-legend');
  board.replaceChildren();
  legend.replaceChildren();
  const document = currentDocument();
  if (!document || !document.state || !document.state.board) {
    board.append(el('p', { class: 'empty-note', text: 'No board in this read.' }));
    legend.append(el('span', { class: 'legend', text: 'no cells to draw' }));
    return;
  }
  const rows = document.state.board.rows;
  const marks = recordedCells();
  for (let row = rows.length - 1; row >= 0; row--) {
    for (let column = 0; column < rows[row].length; column++) {
      const cell = rows[row][column];
      const classes = ['cell'];
      classes.push(cell.occupied === true ? 'occupied' : cell.occupied === false ? 'empty' : 'unknown');
      if (cell.visibility === 'hidden') classes.push('hidden');
      if (cell.visibility === 'cropped') classes.push('cropped');
      const node = el('div', {
        class: classes.join(' '),
        'data-row': row,
        'data-column': column,
        title: `row ${row}, column ${column} · occupancy ${cell.occupied === null ? 'unknown' : cell.occupied} · ${cell.visibility}`,
      });
      if (cell.semantic) node.append(el('span', { class: 'semantic', text: cell.semantic }));
      const mark = marks.get(`${row}|${column}`);
      if (mark) node.append(el('span', { class: 'badge', text: mark.join('/'), title: 'recorded in the review record, not in the read' }));
      node.addEventListener('click', (event) => {
        event.stopPropagation();
        openCellPopover(node, row, column, cell);
      });
      board.append(node);
    }
  }
  for (const [label, cls] of [['occupied', 'occupied'], ['empty', 'empty'], ['unknown', 'unknown'], ['hidden / cropped', 'hidden']]) {
    legend.append(el('span', { class: 'legend' }, [
      el('span', { class: `swatch ${cls}` }),
      el('span', { text: label }),
    ]));
  }
}

function openCellPopover(node, row, column, cell) {
  for (const stale of document.querySelectorAll('.cell-popover')) stale.remove();
  const rows = currentRows().filter((rowItem) => {
    if (rowItem.kind === 'occupancy') return cell.occupied === null;
    if (rowItem.kind === 'visibility') return cell.visibility !== 'visible';
    if (rowItem.kind === 'piece') return cell.occupied === true && cell.semantic === null;
    return false;
  });
  if (!rows.length) return;
  const popover = el('div', { class: 'cell-popover' });
  popover.append(el('p', { class: 'popover-title', text: `row ${row}, column ${column} — record outside the read` }));
  const input = currentViewInput();
  for (const rowItem of rows) {
    const values = rowItem.kind === 'occupancy'
      ? [['occupied', true], ['empty', false]]
      : rowItem.kind === 'visibility'
        ? [['visible', 'visible'], ['cropped', 'cropped'], ['hidden', 'hidden']]
        : (store.payload.pieces || []).map((piece) => [piece, piece]);
    const line = el('div', { class: 'popover-row' }, el('code', { text: rowItem.abstention }));
    for (const [label, value] of values) {
      line.append(el('button', {
        class: 'mini',
        type: 'button',
        text: label,
        onclick: () => {
          const entry = {
            abstention: rowItem.abstention,
            write: rowItem.write,
            slot: rowItem.slot,
            coordinates: { row, column },
            value,
            source: 'reviewer',
          };
          if (input !== null) entry.input = input;
          popover.remove();
          addEntry(entry);
        },
      }));
    }
    popover.append(line);
  }
  const wrap = node.closest('.board-wrap') || node.parentElement;
  const nodeRect = node.getBoundingClientRect();
  const wrapRect = wrap.getBoundingClientRect();
  popover.style.left = `${nodeRect.left - wrapRect.left + nodeRect.width + 4}px`;
  popover.style.top = `${Math.max(0, nodeRect.top - wrapRect.top)}px`;
  wrap.append(popover);
  setTimeout(() => {
    const close = (event) => {
      if (!popover.contains(event.target)) {
        popover.remove();
        document.removeEventListener('click', close);
      }
    };
    document.addEventListener('click', close);
  }, 0);
}

function renderQueue() {
  const target = $('queue');
  target.replaceChildren();
  const document = currentDocument();
  if (!document || !document.state) {
    target.append(el('p', { class: 'empty-note', text: 'No queue: no board document.' }));
    return;
  }
  const queue = document.state.queue || {};
  const items = queue.items || [];
  const card = el('article', { class: 'read-card' });
  card.append(el('h3', { text: 'Queue' }));
  card.append(el('p', { class: 'meta', text: `visibility ${queue.visibility} · start ${queue.start_observed ? 'observed' : 'unobserved'} · end ${queue.end_observed ? 'observed' : 'unobserved'}` }));
  if (queue.visibility === 'absent') {
    card.append(el('p', { class: 'settled', text: 'Absent: the read settled that there is no queue panel here. This is not an empty queue.' }));
  } else if (queue.visibility !== 'visible') {
    card.append(el('p', { class: 'unknown-note', text: 'The queue is not read: this is not an empty queue, and the emitted slots stay unknown.' }));
  }
  if (items.length) {
    const list = el('ol', { class: 'queue-list' });
    items.forEach((item, index) => {
      list.append(el('li', { class: `queue-item ${item.status}` }, [
        el('span', { class: 'index', text: String(index + 1) }),
        el('span', { class: item.status === 'observed' ? 'piece' : 'piece unknown-piece', text: item.status === 'observed' ? item.piece : '?' }),
        el('span', { class: 'status-text', text: item.status }),
      ]));
    });
    card.append(list);
  } else if (queue.visibility === 'visible') {
    card.append(el('p', { class: 'settled', text: 'No slot reported in a visible queue.' }));
  }
  target.append(card);
}

function renderHold() {
  const target = $('hold');
  target.replaceChildren();
  const document = currentDocument();
  if (!document || !document.state) {
    target.append(el('p', { class: 'empty-note', text: 'No hold: no board document.' }));
    return;
  }
  const hold = document.state.hold || {};
  const card = el('article', { class: 'read-card' });
  card.append(el('h3', { text: 'Hold' }));
  if (hold.status === 'observed' && hold.piece) {
    card.append(el('p', { class: 'piece', text: hold.piece }));
  } else if (hold.status === 'empty') {
    card.append(el('p', { class: 'settled', text: 'Empty: the read settled that the hold is empty.' }));
  } else if (hold.status === 'absent') {
    card.append(el('p', { class: 'settled', text: 'Absent: there is no hold panel here, which is a definite read.' }));
  } else {
    card.append(el('p', { class: 'unknown-note', text: `Unknown: the hold was not read (${hold.status}). It is not empty and it is not absent.` }));
  }
  target.append(card);
}

function renderLayers() {
  const target = $('layers');
  target.replaceChildren();
  const document = currentDocument();
  if (!document || !document.state) {
    target.append(el('p', { class: 'empty-note', text: 'No layers: no board document.' }));
    return;
  }
  const card = el('article', { class: 'read-card' });
  card.append(el('h3', { text: 'Active and ghost' }));
  for (const name of ['active', 'ghost']) {
    const layer = document.state[name] || {};
    const line = el('p', { class: 'layer-line' }, el('code', { text: name }));
    if (layer.status === 'observed') {
      line.append(el('span', { text: `${layer.piece} at ${JSON.stringify(layer.cells)}` }));
    } else if (layer.status === 'absent') {
      line.append(el('span', { class: 'settled', text: 'absent — a definite read' }));
    } else {
      line.append(el('span', { class: 'unknown-note', text: `${layer.status} — not absent` }));
    }
    card.append(line);
  }
  target.append(card);
}

function renderLattice() {
  const target = $('lattice');
  target.replaceChildren();
  const document = currentDocument();
  if (!document || !document.state) {
    target.append(el('p', { class: 'empty-note', text: 'No lattice: no board document.' }));
    return;
  }
  const board = document.state.board || {};
  const card = el('article', { class: 'read-card' });
  card.append(el('h3', { text: 'Lattice' }));
  if (board.lattice) {
    card.append(el('p', { class: 'meta', text: `origin ${JSON.stringify(board.lattice.origin)} · u ${JSON.stringify(board.lattice.u)} · v ${JSON.stringify(board.lattice.v)}` }));
  } else {
    card.append(el('p', { class: 'unknown-note', text: 'No image-supported lattice: the read did not register this board, so no cell above is a registration claim.' }));
  }
  target.append(card);
}

/* ----------------------------------------------------------------- review */

function renderReview() {
  const payload = store.payload;
  const body = $('review-body');
  const meta = $('review-meta');
  const rule = $('review-rule');
  const status = $('review-status');
  body.replaceChildren();
  rule.textContent = '';
  status.textContent = '';
  status.className = 'warning';
  $('review-errors').hidden = true;
  if (!payload || payload.ok === false) {
    meta.textContent = 'There is no read document to review.';
    return;
  }
  const work = payload.worklist;
  const records = work.mode === 'batch' ? work.records : null;
  const record = records ? records[store.batch] || {} : work;
  meta.textContent = `${(record.rows || []).length} worklist row${(record.rows || []).length === 1 ? '' : 's'} · derived from review.unresolved and REVIEW_TARGETS`;
  if (record.contract_detail) {
    status.className = 'warning bad';
    status.textContent = record.contract_detail;
  }
  if (!record.matches_contract && record.rows) {
    status.className = 'warning bad';
    status.textContent = record.contract_detail || 'the worklist disagrees with review.unresolved';
  }
  rule.textContent = record.rule || '';
  if (record.status === 'unavailable') {
    body.append(el('p', { class: 'empty-note', text: 'No board survived this read, so there is nothing to review: another image is the only next step.' }));
  } else if (!(record.rows || []).length) {
    body.append(el('p', { class: 'empty-note', text: 'Nothing is waiting: the read settled every slot it reports. There is nothing to review and no row to invent.' }));
  } else {
    for (const row of record.rows) body.append(workRow(row, records ? record.input : null));
  }
  renderErrorBox();
}

function entriesFor(row) {
  if (!store.record) return [];
  const input = currentViewInput();
  return (store.record.entries || []).filter((entry) => entry.abstention === row.abstention
    && (input === null || !entry.input || entry.input === input));
}

function workRow(row, input) {
  const card = el('article', { class: 'work-row' });
  const recorded = entriesFor(row).length;
  card.append(el('div', { class: 'work-head' }, [
    el('code', { class: 'abstention', text: row.abstention }),
    el('span', { class: 'as-read', text: `as read: ${JSON.stringify(row.value)}` }),
    el('span', { class: 'progress', text: `${recorded} of ${row.count} recorded` }),
  ]));
  card.append(el('p', { class: 'rule', text: row.rule }));
  card.append(el('p', { class: 'meta', text: `write ${row.write} · slot ${row.slot}` }));
  card.append(editorFor(row, input));
  const entries = entriesFor(row);
  if (entries.length) {
    const list = el('ul', { class: 'entry-list' });
    if (store.record && store.record.entries) {
      store.record.entries.forEach((entry, index) => {
        if (entry.abstention !== row.abstention) return;
        if (currentViewInput() !== null && entry.input && entry.input !== currentViewInput()) return;
        list.append(el('li', {}, [
          el('code', { text: `${JSON.stringify(entry.coordinates)} → ${JSON.stringify(entry.value)}` }),
          el('button', {
            class: 'mini danger',
            type: 'button',
            text: 'remove',
            onclick: () => removeEntry(index),
          }),
        ]));
      });
    }
    card.append(list);
  }
  return card;
}

function editorFor(row, input) {
  const box = el('div', { class: 'editor' });
  const inventory = currentInventory();
  const first = inventory[row.kind === 'occupancy' ? 'unknown_cells'
    : row.kind === 'visibility' ? 'hidden_cells'
      : row.kind === 'piece' ? 'untyped_cells' : ''] || [];
  const coordinate = first[0] || { row: 0, column: 0 };

  const add = (entry) => {
    if (input !== null) entry.input = input;
    addEntry(entry);
  };

  if (row.kind === 'occupancy' || row.kind === 'visibility' || row.kind === 'piece') {
    const rowInput = el('input', { type: 'number', min: 0, max: 19, value: coordinate.row, class: 'coord' });
    const columnInput = el('input', { type: 'number', min: 0, max: 9, value: coordinate.column, class: 'coord' });
    const select = el('select');
    if (row.kind === 'occupancy') {
      select.append(el('option', { value: 'occupied', text: 'occupied' }), el('option', { value: 'empty', text: 'empty' }));
    } else if (row.kind === 'visibility') {
      for (const value of ['visible', 'cropped', 'hidden']) select.append(el('option', { value, text: value }));
    } else {
      for (const piece of store.payload.pieces || []) select.append(el('option', { value: piece, text: piece }));
    }
    box.append(
      el('label', {}, [el('span', { text: 'row (0 is bottom)' }), rowInput]),
      el('label', {}, [el('span', { text: 'column' }), columnInput]),
      el('label', {}, [el('span', { text: 'value' }), select]),
    );
    box.append(el('button', {
      class: 'button small',
      type: 'button',
      text: 'Record cell',
      onclick: () => add({
        abstention: row.abstention,
        write: row.write,
        slot: row.slot,
        coordinates: { row: Number(rowInput.value), column: Number(columnInput.value) },
        value: row.kind === 'occupancy' ? select.value === 'occupied' : select.value,
        source: 'reviewer',
      }),
    }));
    return box;
  }

  if (row.kind === 'queue-visibility') {
    const select = el('select');
    for (const value of ['visible', 'cropped']) select.append(el('option', { value, text: value }));
    box.append(el('label', {}, [el('span', { text: 'queue visibility' }), select]));
    box.append(el('button', {
      class: 'button small', type: 'button', text: 'Record queue visibility',
      onclick: () => add({ abstention: row.abstention, write: row.write, slot: row.slot,
        coordinates: null, value: select.value, source: 'reviewer' }),
    }));
    return box;
  }

  if (row.kind === 'queue-slot') {
    const index = el('input', { type: 'number', min: 0, value: (inventory.queue_unknown[0] || { index: 0 }).index, class: 'coord' });
    const status = el('select');
    for (const value of ['observed', 'empty']) status.append(el('option', { value, text: value }));
    const piece = el('select');
    piece.append(el('option', { value: '', text: '— no piece —' }));
    for (const value of store.payload.pieces || []) piece.append(el('option', { value, text: value }));
    box.append(
      el('label', {}, [el('span', { text: 'slot index' }), index]),
      el('label', {}, [el('span', { text: 'status' }), status]),
      el('label', {}, [el('span', { text: 'piece' }), piece]),
    );
    box.append(el('button', {
      class: 'button small', type: 'button', text: 'Record slot',
      onclick: () => add({
        abstention: row.abstention, write: row.write, slot: row.slot,
        coordinates: { index: Number(index.value) },
        value: { status: status.value, piece: status.value === 'observed' ? (piece.value || null) : null },
        source: 'reviewer',
      }),
    }));
    return box;
  }

  if (row.kind === 'hold') {
    const status = el('select');
    for (const value of ['observed', 'empty', 'absent']) status.append(el('option', { value, text: value }));
    const piece = el('select');
    piece.append(el('option', { value: '', text: '— no piece —' }));
    for (const value of store.payload.pieces || []) piece.append(el('option', { value, text: value }));
    box.append(
      el('label', {}, [el('span', { text: 'hold status' }), status]),
      el('label', {}, [el('span', { text: 'piece' }), piece]),
    );
    box.append(el('button', {
      class: 'button small', type: 'button', text: 'Record hold',
      onclick: () => add({
        abstention: row.abstention, write: row.write, slot: row.slot, coordinates: null,
        value: { status: status.value, piece: status.value === 'observed' ? (piece.value || null) : null },
        source: 'reviewer',
      }),
    }));
    return box;
  }

  if (row.kind === 'layer') {
    const piece = el('select');
    for (const value of store.payload.pieces || []) piece.append(el('option', { value, text: value }));
    const cells = el('input', { class: 'cells-input', placeholder: 'c,r c,r c,r c,r', spellcheck: 'false' });
    box.append(
      el('label', {}, [el('span', { text: 'piece' }), piece]),
      el('label', {}, [el('span', { text: 'four cells, [column, row]' }), cells]),
    );
    box.append(el('button', {
      class: 'button small', type: 'button', text: 'Record piece',
      onclick: () => {
        const parsed = cells.value.trim().split(/\s+/).filter(Boolean).map((pair) => pair.split(',').map(Number));
        if (parsed.length !== 4 || parsed.some((pair) => pair.length !== 2 || pair.some(Number.isNaN))) {
          showErrors(['cells must be four pairs written as column,row (for example 3,0 4,0 5,0 5,1)']);
          return;
        }
        add({
          abstention: row.abstention, write: row.write, slot: row.slot, coordinates: null,
          value: { piece: piece.value, cells: parsed }, source: 'reviewer',
        });
      },
    }));
    return box;
  }

  box.append(el('p', { class: 'empty-note', text: 'No editor for this row.' }));
  return box;
}

function addEntry(entry) {
  if (!store.record) return;
  const next = clone(store.record);
  next.entries = next.entries || [];
  next.entries.push(entry);
  saveRecord(next);
}

function removeEntry(index) {
  if (!store.record) return;
  const next = clone(store.record);
  next.entries.splice(index, 1);
  saveRecord(next);
}

async function saveRecord(record) {
  store.record = record;
  store.reviewErrors = [];
  try {
    const saved = await api(`/api/session/${store.sessionId}/review`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(record),
    });
    store.record = saved.record;
    store.reviewPath = saved.path;
    store.reviewSha = saved.sha256;
    if (store.payload) {
      store.payload.review = {
        status: 'valid', record: saved.record, errors: [], path: saved.path,
        sha256: saved.sha256,
        url: `/api/session/${store.sessionId}/review.json`,
        export: `/api/session/${store.sessionId}/export/review.json`,
      };
    }
    store.reviewErrors = [];
  } catch (error) {
    store.reviewErrors = (error.body && error.body.errors) || [error.message];
  }
  renderReview();
  renderRecordSummary();
  renderExport();
  renderBoard();
}

function renderErrorBox() {
  const errors = store.reviewErrors;
  const box = $('review-errors');
  box.hidden = !errors.length;
  if (!errors.length) return;
  box.replaceChildren(
    el('p', { text: 'The record was not saved. Nothing was written:' }),
    el('ul', {}, errors.map((error) => el('li', { text: error }))),
  );
}

function showErrors(errors) {
  store.reviewErrors = errors;
  renderErrorBox();
}

function renderRecordSummary() {
  const target = $('record-summary');
  target.replaceChildren();
  const record = store.record;
  const review = (store.payload && store.payload.review) || {};
  if (!record) {
    target.append(el('p', { class: 'empty-note', text: 'There is no read document to bind a review record to.' }));
    return;
  }
  const summary = el('article', { class: 'record-card' });
  summary.append(el('dl', { class: 'record-fields' }, [
    el('dt', { text: 'document sha256' }), el('dd', {}, el('code', { text: record.document_sha256 })),
    el('dt', { text: 'model_id' }), el('dd', {}, el('code', { text: record.model_id || '—' })),
    el('dt', { text: 'image sha256' }), el('dd', {}, el('code', { text: record.image_sha256 || 'one per image (batch)' })),
    el('dt', { text: 'tool / schema' }), el('dd', { text: `${record.tool_version} · ${record.document_schema_version} · ${record.schema}` }),
    el('dt', { text: 'training_admissible' }), el('dd', {}, el('code', {
      class: record.training_admissible ? 'true' : 'false',
      text: String(record.training_admissible) })),
    el('dt', { text: 'entries' }), el('dd', { text: `${(record.entries || []).length} recorded by a person` }),
  ]));
  // A second read compared with this record is a review change. It is never an
  // accuracy score, and the page must not let one look like the other.
  summary.append(el('p', { class: 'hint',
    text: 'A comparison with a second read is a review change, never an accuracy score; this record supervises only the slots it names.' }));
  if (review.status === 'invalid') {
    summary.append(el('p', { class: 'warning bad', text: 'The stored review.json is invalid on disk; it is shown above but not trusted. Discard it to start again from the read.' }));
    summary.append(el('button', {
      class: 'button small danger', type: 'button', text: 'Discard the invalid stored record',
      onclick: () => discardRecord(),
    }));
  } else if (review.status === 'valid') {
    summary.append(el('p', { class: 'settled', text: 'The stored review.json is valid for this read: every entry names a slot the read refused, and the record is not training data.' }));
  } else if (review.status === 'none') {
    summary.append(el('p', { class: 'hint', text: 'No review.json yet. The first correction creates it beside the read.' }));
  }
  target.append(summary);
}

function discardRecord() {
  if (!store.payload || !store.payload.skeleton) return;
  store.record = clone(store.payload.skeleton);
  store.reviewErrors = [];
  saveRecord(store.record);
}

/* ----------------------------------------------------------------- export */

function renderBatchSummary() {
  const target = $('batch-summary');
  if (!target) return;
  target.replaceChildren();
  const payload = store.payload;
  if (!payload || payload.ok === false || !payload.document
      || payload.document.mode !== 'batch') {
    target.hidden = true;
    return;
  }
  target.hidden = false;
  const document = payload.document;
  const inputs = document.inputs || {};
  const summary = document.summary || {};
  const card = el('article', { class: 'export-card' });
  card.append(el('h3', { text: 'The batch' }));
  card.append(el('p', { class: 'meta', text: `${summary.images} record${summary.images === 1 ? '' : 's'} · wall ${summary.wall_seconds} s · ${document.runtime.threads} thread${document.runtime.threads === 1 ? '' : 's'} · median ${document.runtime.median_latency_ms === null ? '—' : Number(document.runtime.median_latency_ms).toLocaleString()} ms per image` }));
  card.append(el('p', { class: 'hint', text: `One process, one checkpoint load. by_exit ${JSON.stringify(summary.by_exit)} · by_decision ${JSON.stringify(summary.by_decision)}` }));
  const table = el('table', { class: 'reference' }, el('thead', {}, el('tr', {}, [
    el('th', { text: 'input' }), el('th', { text: 'exit' }),
    el('th', { text: 'reason' }), el('th', { text: 'decision' }),
  ])));
  const body = el('tbody');
  for (const record of document.records || []) {
    const short = record.input.split('/').slice(-2).join('/');
    body.append(el('tr', {}, [
      el('td', { title: record.input }, el('code', { text: short })),
      el('td', { text: String(record.exit) }),
      el('td', { text: record.reason }),
      el('td', { text: record.decision || '—' }),
    ]));
  }
  table.append(body);
  card.append(table);
  const excluded = inputs.excluded || [];
  const reasons = inputs.excluded_reasons || {};
  card.append(el('h3', { class: 'spaced', text: `Excluded pages: ${excluded.length}` }));
  card.append(el('p', { class: 'hint', text: `Not opened, and recorded rather than dropped: ${JSON.stringify(reasons)}. Every path below is a page the generator wrote beside a render (a mask page or the montage), so no excluded page ever looks like a lost render.` }));
  if (excluded.length) {
    const list = el('details', {}, [
      el('summary', { text: 'Show every excluded path' }),
      el('ul', { class: 'excluded-list' }, excluded.map((entry) => el('li', {}, [
        el('code', { text: entry.input }),
        el('span', { class: 'meta', text: ` · ${entry.reason} · ${entry.detail}` }),
      ]))),
    ]);
    card.append(list);
  }
  target.append(card);
}

function renderExport() {
  const target = $('export');
  target.replaceChildren();
  const payload = store.payload;
  if (!payload || !payload.ok) {
    target.append(el('p', { class: 'empty-note', text: 'There is no read document to hand over yet.' }));
    return;
  }
  const read = payload.read;
  target.append(exportCard('read.json', read.path, read.sha256, read.url, read.export,
    'The tool wrote these bytes; the console served that file unchanged.'));
  const review = payload.review || {};
  const reviewPath = store.reviewPath || review.path;
  const reviewSha = store.reviewSha || review.sha256;
  if (reviewPath) {
    target.append(exportCard('review.json', reviewPath, reviewSha,
      review.url || `/api/session/${store.sessionId}/review.json`,
      review.export || `/api/session/${store.sessionId}/export/review.json`,
      'Your corrections, bound to the read above. A review record is not a label.'));
  } else {
    target.append(el('article', { class: 'export-card empty' }, [
      el('h3', { text: 'review.json' }),
      el('p', { class: 'hint', text: 'No review record yet: record a correction and it is written beside the read.' }),
    ]));
  }
  const validate = el('p', { class: 'command' }, el('code', {
    text: `.venv/Scripts/python.exe tools/viewer/review_record.py --read "${read.path}" --review "${reviewPath || '<review.json>'}"`,
  }));
  target.append(el('article', { class: 'export-card' }, [
    el('h3', { text: 'Validate the pair' }),
    el('p', { class: 'hint', text: 'The validator loads both files, recomputes the read document sha256 and refuses a malformed or tampered review record.' }),
    validate,
  ]));
  renderErrorBox();
}

function exportCard(name, path, sha256, url, download, note) {
  const card = el('article', { class: 'export-card' });
  card.append(el('h3', { text: name }));
  card.append(el('p', { class: 'hint', text: note }));
  if (path) {
    card.append(el('p', { class: 'path' }, [
      el('code', { text: path }),
      el('button', { class: 'mini', type: 'button', text: 'copy path', onclick: () => copy(path) }),
    ]));
  }
  if (sha256) card.append(el('p', { class: 'meta' }, ['sha256 ', el('code', { text: sha256 })]));
  const actions = el('div', { class: 'actions' });
  if (url) actions.append(el('a', { class: 'button small secondary', href: url, target: '_blank', rel: 'noopener', text: 'open' }));
  if (download) actions.append(el('a', { class: 'button small', href: download, text: 'download' }));
  card.append(actions);
  return card;
}

async function copy(text) {
  try {
    await navigator.clipboard.writeText(text);
    setError('load-error', null);
    $('upload-note').textContent = 'The path was copied to the clipboard.';
  } catch (error) {
    $('upload-note').textContent = 'The browser refused clipboard access; select the path above instead.';
  }
}

init();
