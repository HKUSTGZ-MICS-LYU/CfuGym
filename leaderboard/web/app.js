'use strict';
const $ = selector => document.querySelector(selector);
const paths = {
  bar: 'M4 20V9h4v11H4Zm6 0V4h4v16h-4Zm6 0v-7h4v7h-4Z',
  grid: 'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
  book: 'M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5q-5-2-10 1v14',
  external: 'M6 18 18 6M7 6h11v11',
  moon: 'M21 13A9 9 0 1 1 11 3a7.5 7.5 0 0 0 10 10Z',
  sun: 'M17 12a5 5 0 1 1-10 0 5 5 0 0 1 10 0M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1 1m12 12 1 1M5 19l1-1M18 6l1-1',
  send: 'M22 2 2 10l8 4 4 8 8-20ZM10 14 22 2',
  chip: 'M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6 0V2M9 19v3m6 0v-3M2 9h3m0 6H2m17 0h3m0-6h-3',
  tag: 'M3 3h9l10 10-9 9L3 12ZM8 8h.1',
  search: 'M17 10a7 7 0 1 1-14 0 7 7 0 0 1 14 0Zm-2 5 6 6',
  filter: 'M3 7h3m5 0h10M3 17h10m5 0h3M11 7a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0M18 17a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0',
  download: 'M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5',
  close: 'M6 6l12 12M18 6 6 18', right: 'm9 6 6 6-6 6',
  sort: 'm8 9 4-4 4 4m-8 6 4 4 4-4', up: 'M12 20V4m-6 6 6-6 6 6', down: 'M12 4v16m-6-6 6 6 6-6'
};
const icon = name => `<svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="${paths[name]}"/></svg>`;
document.querySelectorAll('[data-icon]').forEach(i => i.outerHTML = icon(i.dataset.icon));
const esc = text => String(text).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;');
const languages = {spinal: 'SpinalHDL', verilog: 'Verilog', amaranth: 'Amaranth'};
const filterLabels = {
  agent: value => value,
  language: value => languages[value],
  reasoning_effort: value => value ?? '—',
  plan_first: value => value == null ? '—' : value ? 'On' : 'Off'
};
const filterKeys = Object.keys(filterLabels);
const columns = {
  score: ['CFU Score', 'Weighted score out of 100, including failed tasks'],
  passed: ['Pass@1', 'Passed tasks / total tasks'],
  speed: ['Speedup', 'Geometric mean across passed tasks'],
  cells: ['Cells', 'Median Yosys cells across passed tasks'],
  input_tokens: ['Input tokens', 'Total input tokens across all tasks, cached included'],
  output_tokens: ['Output tokens', 'Total output tokens across all tasks'],
  cost: ['Total cost', 'Total inference cost in USD'],
  average: ['Cost / bench', 'Mean inference cost per task in USD']
};
const pages = {
  leaderboard: ['CFU Leaderboard', 'Evaluating AI agents on RISC‑V hardware–software co-design.'],
  benchmarks: ['Benchmarks', 'Compare per-task results across the Embench suite.'],
  methodology: ['Methodology', 'How single-submit designs are evaluated, scored and ranked.']
};
let page, preset = !board.suites.full.entries.length && board.suites.mini.entries.length ? 'mini' : 'full';
let sortKey = 'score', order = -1, visible = [];
const suite = () => board.suites[preset];
const label = key => key === 'full' ? 'Full' : 'Mini';
function statusLabel(status) {
  if (status === 'timeout') {
    const seconds = board.defaults?.timeout ?? 3600;
    return `out of time (${seconds % 60 ? `${seconds} s` : `${seconds / 60} min`})`;
  }
  if (status === 'budget_exhausted') {
    const tokens = board.defaults?.max_total_tokens ?? 20000000;
    const short = tokens >= 1000000 ? `${tokens / 1000000}M` : tokens.toLocaleString('en-US');
    return `out of tokens (${short})`;
  }
  return status.replace('_', ' ');
}
const metric = (key, value) => {
  if (value == null) return 'N/A';
  switch (key) {
    case 'cells': return value.toLocaleString('en-US');
    case 'input_tokens': case 'output_tokens':
      if (value >= 1e9) return (value / 1e9).toFixed(2) + 'B';
      if (value >= 1e6) return (value / 1e6).toFixed(2) + 'M';
      if (value >= 1e3) return (value / 1e3).toFixed(1) + 'K';
      return value.toLocaleString('en-US');
    case 'cost': case 'average': return '$' + value.toFixed(2);
    case 'speed': return value.toFixed(2) + '×';
    case 'passed': return `${value}<span class="denom">/${suite().tasks.length}</span>`;
    default: return value.toFixed(2);
  }
};
function modelLabel(e) {
  return `${esc(e.model)} <span class="effort" title="Reasoning effort">${esc(filterLabels.reasoning_effort(e.reasoning_effort))}</span>`;
}
function configLabel(e) {
  return `${esc(e.agent)} · ${languages[e.language]} · Plan ${filterLabels.plan_first(e.plan_first)}`;
}
function identity(e, expanded = false) {
  const brands = {Claude: 'claude-color', GPT: 'openai', Gemini: 'gemini-color', DeepSeek: 'deepseek-color', Qwen: 'qwen-color', Devstral: 'mistral-color'};
  const logo = Object.entries(brands).find(([prefix]) => e.model.startsWith(prefix))?.[1] || 'mark';
  return `<span class="identity"><img class="${logo}" src="assets/${logo}.svg" width="27" height="27" alt=""><span><strong>${modelLabel(e)}</strong><small>${expanded ? configLabel(e) : esc(e.agent)}</small></span></span>`;
}
function rank(n) {
  if (n > 3) return n;
  return `<span class="medal m${n}"><svg viewBox="0 0 28 32" aria-hidden="true"><path fill="currentColor" d="M5 17h18v14l-9-4-9 4z"/><circle cx="14" cy="13" r="12" fill="currentColor"/><circle cx="14" cy="13" r="10" fill="white" fill-opacity=".42" stroke="white"/></svg><b>${n}</b></span>`;
}
function heading(key) {
  const active = sortKey === key;
  return `<th aria-sort="${active ? (order > 0 ? 'ascending' : 'descending') : 'none'}"><button data-sort="${key}" title="${columns[key][1]}">${columns[key][0]}${icon(active ? order > 0 ? 'up' : 'down' : 'sort')}</button></th>`;
}
function table() {
  return `<div class="scroll"><table class="rankings"><thead><tr><th>Rank</th><th>Model / Agent</th><th>Provider</th><th>HDL</th><th title="Separate planning phase before implementation">Plan</th>${Object.keys(columns).map(heading).join('')}<th></th></tr></thead><tbody>${visible.map(e => `
    <tr data-id="${e.id}"><td>${rank(e.rank)}</td><td><button class="open" aria-haspopup="dialog">${identity(e)}</button></td>
    <td>${esc(e.provider ?? '—')}</td><td>${languages[e.language]}</td><td><span class="plan${e.plan_first ? ' enabled' : ''}">${filterLabels.plan_first(e.plan_first)}</span></td>
    <td><div class="score">${metric('score', e.score)}<span class="track"><span style="width:${e.score}%"></span></span></div></td>
    ${['passed', 'speed', 'cells', 'input_tokens', 'output_tokens', 'cost', 'average'].map(k => `<td${['input_tokens', 'output_tokens'].includes(k) && e[k] != null ? ` title="${e[k].toLocaleString('en-US')}"` : ''}>${metric(k, e[k])}</td>`).join('')}<td>${icon('right')}</td></tr>`).join('')}</tbody></table></div>`;
}
function matrix() {
  const {tasks, weights} = suite();
  return `<div class="scroll"><table class="matrix"><thead><tr><th>Benchmark</th>${visible.map(e => `<th>${modelLabel(e)}<small>${configLabel(e)}</small></th>`).join('')}</tr></thead>
    <tbody>${tasks.map(t => `<tr><th>${t}${weights ? ` <small>Weight ${weights[t]}</small>` : ''}</th>${visible.map(e => {
      const r = e.results[t];
      return `<td><button data-id="${e.id}" data-task="${t}" style="--weight:${r.score}%" title="${t} · ${esc(e.model)} · ${statusLabel(r.status)}">${r.status === 'passed' ? metric('score', r.score) : statusLabel(r.status)}</button></td>`;
    }).join('')}</tr>`).join('')}</tbody></table></div>`;
}
function render() {
  const query = $('#search').value.trim().toLowerCase();
  const filters = filterKeys.filter(k => $('#' + k).value);
  $('#count').textContent = filters.length || '';
  $('#presets').innerHTML = Object.entries(board.suites).map(([key, s]) => `<button data-preset="${key}" aria-pressed="${key === preset}">${label(key)} <span>${s.tasks.length}</span></button>`).join('');
  const {entries} = suite();
  visible = entries.map((e, id) => ({...e, id, rank: entries.findIndex(a => a.score === e.score) + 1}))
    .filter(e => `${e.model} ${e.provider ?? ''} ${e.agent}`.toLowerCase().includes(query) && filters.every(k => String(e[k]) === $('#' + k).value));
  if (page === 'leaderboard') visible.sort((a, b) => {
    const x = a[sortKey], y = b[sortKey];
    return x == null || y == null ? (x == null) - (y == null) : order * (x - y);
  });
  $('#export').disabled = !visible.length;
  const grid = page === 'benchmarks' ? (visible.length ? matrix() : '') : table();
  $('#results').innerHTML = grid + (visible.length ?
    `<div class="summary"><span>${visible.length} of ${entries.length} configurations</span><span>${page === 'benchmarks' ? 'CFU Score · Select a cell for details' : 'Select a model for per-benchmark results'}</span></div>` :
    `<div class="empty">${entries.length ? 'No matching models. <button class="link" id="clear">Clear search and filters</button>' : 'No results published for this suite yet.'}</div>`);
}
function details(id, task) {
  const e = suite().entries[id];
  $('#identity').innerHTML = `<div id="detail-name">${identity(e, true)}</div>`;
  $('#breakdown').innerHTML = `<div class="stats"><strong>${label(preset)} · ${metric('score', e.score)} pts</strong><span>${metric('passed', e.passed)} passed</span><span>${metric('input_tokens', e.input_tokens)} input tokens</span><span>${metric('output_tokens', e.output_tokens)} output tokens</span><span>${metric('cost', e.cost)} total</span><span>${metric('average', e.average)} / bench</span></div>
    <div class="scroll"><table><thead><tr><th>Benchmark</th><th>Status</th><th>Score</th><th>Speedup</th><th>Cells</th><th>Input tokens</th><th>Output tokens</th><th>Cost</th></tr></thead><tbody>${Object.entries(e.results).map(([name, r]) => `<tr class="${name === task ? 'selected' : ''}"><td>${name}</td><td class="${r.status === 'passed' ? 'pass' : 'fail'}">${statusLabel(r.status)}</td>${['score', 'speed', 'cells', 'input_tokens', 'output_tokens', 'cost'].map(k => `<td>${metric(k, r[k])}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
  $('#detail').showModal();
  $('#detail').scrollTop = 0;
  $('.selected')?.scrollIntoView({block: 'center'});
}
function exportCSV() {
  const rows = [['source', 'suite', 'rank', 'model', 'provider', ...filterKeys, ...Object.keys(columns), 'task', 'status', 'task_score', 'speedup', 'num_cells', 'task_input_tokens', 'task_output_tokens', 'task_cost_usd']];
  for (const e of visible) for (const [t, r] of Object.entries(e.results)) {
    rows.push(['reviewed', preset, e.rank, e.model, e.provider ?? '', ...filterKeys.map(k => e[k]), ...Object.keys(columns).map(k => e[k]), t, r.status, r.score, r.speed, r.cells, r.input_tokens, r.output_tokens, r.cost]);
  }
  const quote = v => '"' + String(v ?? '').replace(/^\s*[=+@-]/, "'$&").replaceAll('"', '""') + '"';
  const csv = rows.map(row => row.map(quote).join(',')).join('\r\n');
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([csv], {type: 'text/csv;charset=utf-8'}));
  a.download = `cfugym-${preset}.csv`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
function navigate() {
  page = location.hash.slice(1);
  if (!Object.hasOwn(pages, page)) page = 'leaderboard';
  document.querySelectorAll('nav a').forEach(a => {
    if (a.hash === '#' + page) a.setAttribute('aria-current', 'page');
    else a.removeAttribute('aria-current');
  });
  $('h1').textContent = pages[page][0];
  document.title = `${pages[page][0]} · CfuGym-Bench`;
  $('#subtitle').textContent = pages[page][1];
  $('#board').hidden = page === 'methodology';
  $('#method').hidden = !$('#board').hidden;
  $('#detail').close();
  render();
  window.scrollTo(0, 0);
}
function theme(dark) {
  document.documentElement.classList.toggle('dark', dark);
  $('#theme').innerHTML = icon(dark ? 'sun' : 'moon');
  $('#theme').setAttribute('aria-pressed', dark);
}
for (const k of filterKeys) {
  const choices = new Set(Object.values(board.suites).flatMap(s => s.entries.map(e => e[k])));
  const select = $('#' + k);
  select.add(new Option('All', ''));
  choices.forEach(v => select.add(new Option(filterLabels[k](v), String(v))));
  select.onchange = render;
}
const defaults = board.defaults;
const duration = seconds => seconds % 60 ? `${seconds} s` : `${seconds / 60} min`;
const limit = n => n === 0 ? 'Unlimited' : n.toLocaleString('en-US');
$('#solve-time').textContent = duration(defaults.timeout);
$('#grade-time').textContent = duration(defaults.grade_timeout);
$('#plan-time').textContent = duration(defaults.plan_timeout);
$('#check-limit').textContent = defaults.max_checks;
$('#call-budget').textContent = limit(defaults.max_llm_calls);
$('#token-budget').textContent = limit(defaults.max_total_tokens);
$('#run-defaults').textContent = [
  `${label(defaults.preset)} (${defaults.task_count} tasks)`,
  `Runs per task: ${defaults.repeats}`, `Parallel jobs: ${defaults.jobs}`,
  defaults.agent === 'opencode' ? 'OpenCode' : defaults.agent,
  languages[defaults.hw_lang], `Plan: ${filterLabels.plan_first(defaults.plan_first)}`,
  defaults.allow_network ? 'Open network' : 'Closed network', defaults.image
].join(' · ');
$('#weights').textContent = Object.entries(board.suites.mini.weights).map(([t, w]) => `${t} (${w})`).join(', ');
$('#board').onclick = event => {
  const action = event.target.closest('button, tr[data-id]');
  if (!action) return;
  const {sort, preset: key} = action.dataset;
  if (key) { preset = key; render(); }
  if (sort) {
    order = sortKey === sort ? -order : ['cost', 'average', 'cells', 'input_tokens', 'output_tokens'].includes(sort) ? 1 : -1;
    sortKey = sort;
    render();
    $(`[data-sort="${sort}"]`).focus({preventScroll: true});
  }
  const row = action.closest('[data-id]');
  if (row) details(row.dataset.id, row.dataset.task);
  if (['reset', 'clear'].includes(action.id)) {
    $('#search').value = '';
    filterKeys.forEach(k => { $('#' + k).value = ''; });
    render();
  }
};
$('#filters').onclick = () => {
  $('#panel').hidden = !$('#panel').hidden;
  $('#filters').setAttribute('aria-expanded', !$('#panel').hidden);
};
$('#search').oninput = render;
$('#export').onclick = exportCSV;
$('#close').onclick = () => $('#detail').close();
$('#detail').onclick = event => { if (event.target === $('#detail')) $('#detail').close(); };
$('#theme').onclick = () => {
  const dark = !document.documentElement.classList.contains('dark');
  theme(dark);
  try { localStorage.setItem('cfu-dark', dark); } catch {}
};
let dark = false;
try { dark = localStorage.getItem('cfu-dark') === 'true'; } catch {}
theme(dark);
window.addEventListener('hashchange', navigate);
navigate();
