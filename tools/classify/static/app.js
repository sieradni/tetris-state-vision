'use strict';

/* The classifier page: one capture, one question, one keystroke.
   It records a grouping label and an optional free-text note about the image.
   No cell, no occupancy, no score, and every answer lives on the server so a
   refresh never loses a choice. */

const els = {
  counter: document.getElementById('counter'),
  remaining: document.getElementById('remaining'),
  filter: document.getElementById('filter'),
  showboxes: document.getElementById('showboxes'),
  labels: document.getElementById('labels'),
  save: document.getElementById('save-labels'),
  exportBtn: document.getElementById('do-export'),
  shot: document.getElementById('shot'),
  overlay: document.getElementById('overlay'),
  meta: document.getElementById('meta'),
  answer: document.getElementById('answer'),
  note: document.getElementById('note'),
  choices: document.getElementById('choices'),
  other: document.getElementById('other'),
  flag: document.getElementById('flag'),
  status: document.getElementById('status'),
};

const state = {
  samples: [],
  index: 0,
  labels: [],
  answers: {},
  last: null,
  busy: false,
  showBoxes: true,
  filterUnanswered: true,
};

function entryFor(sample) {
  return state.answers[sample.sample_id] || { group: null, flagged: false, note: '' };
}

function answered(sample) {
  return !!entryFor(sample).group;
}

function current() {
  return state.samples[state.index];
}

function say(text, kind) {
  els.status.textContent = text || '';
  els.status.className = 'status' + (kind ? ' ' + kind : '');
}

async function get(url) {
  const response = await fetch(url);
  const value = await response.json();
  if (!response.ok) throw new Error(value.detail || response.statusText);
  return value;
}

async function post(url, body) {
  const response = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  const value = await response.json();
  if (!response.ok) throw new Error(value.detail || response.statusText);
  return value;
}

function boxToPercent(box) {
  const cx = box[0];
  const cy = box[1];
  const width = box[2];
  const height = box[3];
  return {
    left: (cx - width / 2) * 100,
    top: (cy - height / 2) * 100,
    width: width * 100,
    height: height * 100,
  };
}

function nextIndex(from, delta) {
  const n = state.samples.length;
  if (!n) return 0;
  for (let i = 1; i <= n; i++) {
    const j = ((from + delta * i) % n + n) % n;
    if (!state.filterUnanswered || !answered(state.samples[j])) return j;
  }
  return ((from + delta) % n + n) % n;
}

function firstUnanswered() {
  const index = state.samples.findIndex((sample) => !answered(sample));
  return index < 0 ? 0 : index;
}

function progress() {
  const total = state.samples.length;
  const done = state.samples.filter(answered).length;
  const flagged = state.samples.filter((s) => entryFor(s).flagged).length;
  const noted = state.samples.filter((s) => entryFor(s).note).length;
  els.counter.textContent = done + ' / ' + total;
  const parts = [total - done + ' left'];
  if (noted) parts.push(noted + ' noted');
  if (flagged) parts.push(flagged + ' flagged');
  els.remaining.textContent = parts.join(' \u00b7 ');
}

function renderChoices() {
  const sample = current();
  const picked = sample ? entryFor(sample).group : null;
  els.choices.innerHTML = '';
  state.labels.forEach((name, index) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'choice' + (name === picked ? ' picked' : '');
    if (index < 9) {
      const key = document.createElement('span');
      key.className = 'key';
      key.textContent = String(index + 1);
      button.appendChild(key);
    }
    button.appendChild(document.createTextNode(name));
    button.addEventListener('click', () => pick(name));
    els.choices.appendChild(button);
  });
}

function renderOverlay(sample) {
  const show = state.showBoxes && !!sample.boxes;
  els.overlay.classList.toggle('hidden', !show);
  els.overlay.innerHTML = '';
  if (!show) return;
  for (const name of ['board', 'hold', 'queue']) {
    const box = sample.boxes[name];
    if (!box) continue;
    const div = document.createElement('div');
    div.className = 'box ' + name;
    const rect = boxToPercent(box);
    div.style.left = rect.left + '%';
    div.style.top = rect.top + '%';
    div.style.width = rect.width + '%';
    div.style.height = rect.height + '%';
    els.overlay.appendChild(div);
  }
}

function render() {
  const sample = current();
  if (!sample) {
    say('no captures in the manifest');
    return;
  }
  els.shot.src = '/img/' + encodeURIComponent(sample.sample_id);
  const entry = entryFor(sample);
  els.answer.textContent = entry.group
    ? 'answered: ' + entry.group
    : (entry.flagged ? 'flagged, not answered' : '');

  const parts = [sample.image];
  if (sample.date) parts.push(sample.date);
  if (sample.width) parts.push(sample.width + '\u00d7' + sample.height);
  els.meta.textContent = parts.join('  \u00b7  ');

  renderOverlay(sample);
  if (document.activeElement !== els.note) els.note.value = entry.note || '';
  els.flag.classList.toggle('flagged', !!entry.flagged);
  renderChoices();
  progress();
  prefetch();
}

function prefetch() {
  if (!state.samples.length) return;
  for (const step of [1, 2]) {
    const sample = state.samples[(state.index + step) % state.samples.length];
    if (!sample) continue;
    const image = new Image();
    image.src = '/img/' + encodeURIComponent(sample.sample_id);
  }
}

async function record(sample, patch) {
  const existing = entryFor(sample);
  const entry = {
    group: 'group' in patch ? patch.group : (existing.group || null),
    flagged: 'flagged' in patch ? !!patch.flagged : !!existing.flagged,
    note: 'note' in patch ? patch.note : (existing.note || ''),
  };
  state.busy = true;
  try {
    await post('/api/answer', {
      sample_id: sample.sample_id,
      group: entry.group,
      flagged: entry.flagged,
      note: entry.note,
    });
    if (entry.group || entry.flagged || entry.note) state.answers[sample.sample_id] = entry;
    else delete state.answers[sample.sample_id];
    progress();
    return entry;
  } catch (error) {
    say(String(error.message || error), 'bad');
    return null;
  } finally {
    state.busy = false;
  }
}

async function pick(group) {
  if (state.busy) return;
  const sample = current();
  if (!sample) return;
  const saved = await record(sample, { group: group });
  if (!saved) return;
  state.last = group;
  state.index = nextIndex(state.index, 1);
  render();
}

async function repeatAnswer() {
  const sample = current();
  if (!sample) return;
  const group = entryFor(sample).group || state.last;
  if (!group) {
    say('nothing to repeat yet: pick a group first', 'bad');
    return;
  }
  await pick(group);
}

async function stepBack() {
  if (state.samples.length < 2) return;
  const target = (state.index - 1 + state.samples.length) % state.samples.length;
  const sample = state.samples[target];
  const cleared = entryFor(sample).group;
  state.index = target;
  await record(sample, { group: null, flagged: false, note: '' });
  render();
  say(cleared ? 'cleared ' + cleared + ' on ' + sample.image : 'back to ' + sample.image);
}

async function toggleFlag() {
  const sample = current();
  if (!sample) return;
  const next = !entryFor(sample).flagged;
  const saved = await record(sample, { flagged: next });
  if (!saved) return;
  render();
  say(next ? 'flagged: something about this capture is wrong' : 'flag removed');
}

async function saveNote() {
  const sample = current();
  if (!sample) return;
  const note = els.note.value.trim().slice(0, 500);
  const before = entryFor(sample).note || '';
  els.note.value = note;
  if (note === before) {
    els.note.blur();
    return;
  }
  const saved = await record(sample, { note: note });
  if (!saved) return;
  els.note.blur();
  say(note ? 'note saved' : 'note cleared');
}

function jumpUnanswered() {
  const n = state.samples.length;
  for (let i = 1; i <= n; i++) {
    const index = (state.index + i) % n;
    if (!answered(state.samples[index])) {
      state.index = index;
      render();
      return;
    }
  }
  say('every capture is answered', 'good');
}

async function saveLabels(names) {
  try {
    const result = await post('/api/labels', { labels: names });
    state.labels = result.labels;
    els.labels.value = state.labels.join('\n');
    renderChoices();
    say('list saved: ' + state.labels.length + ' groups');
  } catch (error) {
    say(String(error.message || error), 'bad');
  }
}

els.note.addEventListener('keydown', (event) => {
  if (event.key === 'Escape') {
    els.note.value = entryFor(current()).note || '';
    els.note.blur();
    return;
  }
  if (event.key !== 'Enter') return;
  event.preventDefault();
  saveNote();
});

els.other.addEventListener('keydown', async (event) => {
  if (event.key === 'Escape') {
    els.other.value = '';
    els.other.blur();
    return;
  }
  if (event.key !== 'Enter') return;
  event.preventDefault();
  const name = els.other.value.trim();
  if (!name) return;
  if (!state.labels.includes(name)) await saveLabels(state.labels.concat([name]));
  els.other.value = '';
  els.other.blur();
  pick(name);
});

els.save.addEventListener('click', () => {
  const names = els.labels.value
    .split('\n')
    .map((line) => line.trim())
    .filter((line, index, all) => line && all.indexOf(line) === index);
  saveLabels(names);
});

els.exportBtn.addEventListener('click', async () => {
  try {
    const result = await get('/api/export');
    say('exported ' + result.path + ' \u00b7 ' + result.answered + '/' + result.total +
        ' answered \u00b7 ' + result.noted + ' noted \u00b7 ' + result.flagged +
        ' flagged \u00b7 sha256 ' + result.sha256.slice(0, 16) + '\u2026', 'good');
  } catch (error) {
    say(String(error.message || error), 'bad');
  }
});

els.filter.addEventListener('change', () => {
  state.filterUnanswered = els.filter.checked;
});

els.showboxes.addEventListener('change', () => {
  state.showBoxes = els.showboxes.checked;
  const sample = current();
  if (sample) renderOverlay(sample);
});

document.addEventListener('keydown', (event) => {
  const target = event.target;
  const typing = target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA');
  if (event.key === 'Escape' && typing) {
    target.blur();
    return;
  }
  if (typing) return;
  if (event.metaKey || event.ctrlKey || event.altKey) return;

  if (/^[1-9]$/.test(event.key)) {
    const name = state.labels[Number(event.key) - 1];
    if (name) {
      event.preventDefault();
      pick(name);
    }
    return;
  }
  if (event.key === '0' || event.key === 'o' || event.key === 'O') {
    event.preventDefault();
    els.other.focus();
    return;
  }
  if (event.key === 'n' || event.key === 'N') {
    event.preventDefault();
    els.note.focus();
    els.note.select();
    return;
  }
  if (event.key === 'Enter') {
    event.preventDefault();
    repeatAnswer();
    return;
  }
  if (event.key === 'Backspace') {
    event.preventDefault();
    stepBack();
    return;
  }
  if (event.key === 'f' || event.key === 'F') {
    event.preventDefault();
    toggleFlag();
    return;
  }
  if (event.key === 'u' || event.key === 'U') {
    event.preventDefault();
    jumpUnanswered();
    return;
  }
  if (event.key === 'b' || event.key === 'B') {
    event.preventDefault();
    els.showboxes.checked = !els.showboxes.checked;
    state.showBoxes = els.showboxes.checked;
    const sample = current();
    if (sample) renderOverlay(sample);
  }
});

async function boot() {
  state.filterUnanswered = els.filter.checked;
  state.showBoxes = els.showboxes.checked;
  try {
    const data = await get('/api/samples');
    state.samples = data.samples;
    state.labels = data.labels;
    state.answers = data.answers || {};
    els.labels.value = state.labels.join('\n');
    state.index = state.filterUnanswered ? firstUnanswered() : 0;
    render();
    say(data.samples.length + ' captures from ' + data.manifest);
  } catch (error) {
    say('the sample list could not be loaded: ' + String(error.message || error), 'bad');
  }
}

boot();
