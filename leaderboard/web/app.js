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
const PAGE_SIZE = 20;
const columnsByRule = {
  naive_yosys: {
    score: ['CFU Score', 'Weighted score out of 100, including failed tasks'],
    passed: ['Pass@1', 'Passed tasks / total tasks'],
    speed: ['Speedup', 'Geometric mean across passed tasks'],
    cells: ['Cells', 'Median Yosys cells across passed tasks'],
    input_tokens: ['Input tokens', 'Total input tokens across all tasks, cached included'],
    output_tokens: ['Output tokens', 'Total output tokens across all tasks'],
    cost: ['Total cost', 'Total inference cost in USD'],
    average: ['Cost / bench', 'Mean inference cost per task in USD']
  },
  vivado: {
    score: ['CFU Score', 'Weighted Vivado score out of 100, including failed tasks'],
    passed: ['Pass@1', 'Passed tasks / total tasks'],
    speed: ['Eff. speedup', 'Geometric mean of raw speedup × capped Fmax gain across passed tasks'],
    fmax_mhz: ['Fmax', 'Median estimated SoC Fmax from post-route setup slack'],
    area_score: ['Area score', 'Median weighted CFU post-route device utilization (lower is better)'],
    input_tokens: ['Input tokens', 'Total input tokens across all tasks, cached included'],
    output_tokens: ['Output tokens', 'Total output tokens across all tasks'],
    cost: ['Total cost', 'Total inference cost in USD'],
    average: ['Cost / bench', 'Mean inference cost per task in USD']
  }
};
const taskColumns = {
  naive_yosys: ['score', 'speed', 'cells', 'input_tokens', 'output_tokens', 'cost'],
  vivado: ['score', 'raw_speed', 'speed', 'fmax_mhz', 'freq_factor', 'setup_slack_ns',
           'hold_slack_ns', 'area_score', 'lut', 'ff', 'bram_36k', 'dsp',
           'input_tokens', 'output_tokens', 'cost']
};
const taskHeaders = {
  score: 'Score', speed: 'Eff. speedup', raw_speed: 'Raw speedup', cells: 'Cells',
  fmax_mhz: 'Fmax', freq_factor: 'Freq factor', setup_slack_ns: 'Setup slack',
  hold_slack_ns: 'Hold slack', area_score: 'Area score', lut: 'LUT', ff: 'FF',
  bram_36k: 'BRAM36', dsp: 'DSP', input_tokens: 'Input tokens',
  output_tokens: 'Output tokens', cost: 'Cost'
};
const pages = {
  leaderboard: ['CFU Leaderboard', 'Evaluating AI agents on RISC‑V hardware–software co-design.'],
  benchmarks: ['Benchmarks', 'Compare per-task results across the Embench and TFLM suites.'],
  methodology: ['Methodology', 'How single-submit designs are evaluated, scored and ranked.']
};
const ruleState = {};
for (const id of board.rule_order) {
  const rule = board.rules[id];
  ruleState[id] = {
    preset: rule.suites.full.entries.length || !rule.suites.mini.entries.length ? 'full' : 'mini',
    pageIndex: 1, sortKey: 'score', order: -1, collapsed: false, visible: [],
    expandedModels: new Set(), expandableModels: []
  };
}
let page = 'leaderboard';
const presetLabels = {full: 'Embench-Full', mini: 'Embench-Mini', tflm: 'TFLM-Full', 'tflm-mini': 'TFLM-Mini'};
const label = key => presetLabels[key] ?? key;
const columnsFor = ruleId => columnsByRule[board.rules[ruleId].kind];
const suiteFor = ruleId => board.rules[ruleId].suites[ruleState[ruleId].preset];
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
const failureReasonLabels = {
  speedup_floor: 'below 1.05× floor',
  cfu_sim_failed: 'CFU simulation failed',
  cfu_sw_failed: 'workload build failed',
  soc_gen_failed: 'SoC generation failed',
  yosys_failed: 'cost estimation failed',
  invalid_submission: 'invalid submission',
  reference_invalid: 'reference invalid',
  reference_mismatch: 'result mismatch'
};
function failureReasonLabel(reason) {
  if (!reason) return '';
  return failureReasonLabels[reason] ?? String(reason).replaceAll('_', ' ');
}
function statusTitle(record) {
  const label = statusLabel(record.status);
  const parts = [record.reason ? `${label} · ${record.reason}` : label];
  if (record.budget_exhausted || record.grade_trigger === 'budget_exhausted') {
    parts.push('budget exhausted');
  } else if (record.grade_trigger === 'timeout') {
    parts.push('out of time');
  }
  if (record.forced_grade) parts.push('auto-sealed and graded');
  return parts.join(' · ');
}
function statusCell(record) {
  const label = esc(statusLabel(record.status));
  if (!record.reason) return label;
  return `<span class="status-main">${label}</span><small class="reason" title="reason: ${esc(record.reason)}">${esc(failureReasonLabel(record.reason))}</small>`;
}
function budgetFlag(record) {
  if (!record) return '';
  const exhausted = record.budget_exhausted === true || record.grade_trigger === 'budget_exhausted';
  const timedOut = record.grade_trigger === 'timeout';
  if (!exhausted && !timedOut) return '';
  if (record.status === 'budget_exhausted' || record.status === 'timeout') return '';
  const label = exhausted ? 'out of tokens' : 'out of time';
  const detail = record.forced_grade
    ? `auto-sealed and graded after ${exhausted ? 'token/call budget exhaustion' : 'wall-clock timeout'}`
    : (exhausted ? 'budget exhausted' : 'wall-clock timeout');
  return `<span class="budget-flag" title="${esc(detail)}">${esc(label)}</span>`;
}
const metric = (key, value, ruleId = board.rule_order[0]) => {
  if (value == null) return 'N/A';
  switch (key) {
    case 'cells': case 'lut': case 'ff': case 'bram_36k': case 'dsp':
      return Number.isInteger(value) ? value.toLocaleString('en-US')
        : value.toLocaleString('en-US', {maximumFractionDigits: 2});
    case 'fmax_mhz': return value.toFixed(1) + ' MHz';
    case 'area_score': return value.toFixed(3);
    case 'freq_factor': return value.toFixed(3) + '×';
    case 'setup_slack_ns': case 'hold_slack_ns': return value.toFixed(3) + ' ns';
    case 'input_tokens': case 'output_tokens':
      if (value >= 1e9) return (value / 1e9).toFixed(2) + 'B';
      if (value >= 1e6) return (value / 1e6).toFixed(2) + 'M';
      if (value >= 1e3) return (value / 1e3).toFixed(1) + 'K';
      return value.toLocaleString('en-US');
    case 'cost': case 'average': return '$' + value.toFixed(2);
    case 'speed': return value.toFixed(2) + '×';
    case 'passed': return `${value}<span class="denom">/${suiteFor(ruleId).tasks.length}</span>`;
    default: return value.toFixed(2);
  }
};
const cachePercent = ratio => {
  const value = ratio * 100;
  return (value < 10 ? value.toFixed(1) : value.toFixed(0)) + '%';
};
function inputTokens(value, cached, ratio) {
  if (value == null) return 'N/A';
  const text = metric('input_tokens', value);
  if (ratio == null) return text;
  const title = cached == null
    ? `${cachePercent(ratio)} cached input`
    : `${cached.toLocaleString('en-US')} of ${value.toLocaleString('en-US')} input tokens cached (${cachePercent(ratio)})`;
  return `${text}<sup class="cache-ratio" title="${title}">${cachePercent(ratio)}</sup>`;
}
function valueCell(key, entry, ruleId) {
  const value = entry[key];
  if (key === 'input_tokens') {
    return `<td${value != null ? ` title="${value.toLocaleString('en-US')} input tokens"` : ''}>${inputTokens(value, entry.cached_input_tokens, entry.cache_ratio)}</td>`;
  }
  if (key === 'output_tokens') {
    return `<td${value != null ? ` title="${value.toLocaleString('en-US')}"` : ''}>${metric(key, value, ruleId)}</td>`;
  }
  return `<td>${metric(key, value, ruleId)}</td>`;
}
function modelLabel(e) {
  return `${esc(e.model)} <span class="effort" title="Reasoning effort">${esc(filterLabels.reasoning_effort(e.reasoning_effort))}</span>`;
}
function configLabel(e) {
  return `${esc(e.agent)} · ${languages[e.language]} · Plan ${filterLabels.plan_first(e.plan_first)}`;
}
function identity(e, expanded = false) {
  const brands = {Claude: 'claude-color', GPT: 'openai', Gemini: 'gemini-color', DeepSeek: 'deepseek-color', Qwen: 'qwen-color', Devstral: 'mistral-color', GLM: 'zai', Muse: 'meta-color'};
  const logo = Object.entries(brands).find(([prefix]) => e.model.startsWith(prefix))?.[1] || 'mark';
  return `<span class="identity"><img class="${logo}" src="assets/${logo}.svg" width="27" height="27" alt=""><span><strong>${modelLabel(e)}</strong><small>${expanded ? configLabel(e) : esc(e.agent)}</small></span></span>`;
}
function rank(n) {
  if (n > 3) return n;
  return `<span class="medal m${n}"><svg viewBox="0 0 28 32" aria-hidden="true"><path fill="currentColor" d="M5 17h18v14l-9-4-9 4z"/><circle cx="14" cy="13" r="12" fill="currentColor"/><circle cx="14" cy="13" r="10" fill="white" fill-opacity=".42" stroke="white"/></svg><b>${n}</b></span>`;
}
function heading(key, columns, state) {
  const active = state.sortKey === key;
  return `<th aria-sort="${active ? (state.order > 0 ? 'ascending' : 'descending') : 'none'}"><button data-sort="${key}" title="${columns[key][1]}">${columns[key][0]}${icon(active ? state.order > 0 ? 'up' : 'down' : 'sort')}</button></th>`;
}
function compareEntries(a, b, state) {
  const x = a[state.sortKey], y = b[state.sortKey];
  return x == null || y == null ? (x == null) - (y == null) : state.order * (x - y);
}
function groupModels(entries) {
  const groups = new Map();
  for (const entry of entries) {
    if (!groups.has(entry.model)) groups.set(entry.model, []);
    groups.get(entry.model).push(entry);
  }
  return [...groups.entries()].map(([model, variants]) => {
    variants.sort((a, b) => b.score - a.score || a.rank - b.rank || a.id - b.id);
    return {model, variants, best: variants[0]};
  });
}
function variantToggle(entry, ruleId, wide = false) {
  const group = entry._group;
  if (!group || group.variants.length < 2 || !entry._isGroupFirst) return '';
  const expanded = ruleState[ruleId].expandedModels.has(group.model);
  const text = wide ? `${group.variants.length} variants` : `${group.variants.length}`;
  return `<button class="variant-toggle${wide ? ' matrix-toggle' : ''}" data-expand="${esc(group.model)}" aria-expanded="${expanded}" title="${expanded ? 'Hide' : 'Show'} ${group.variants.length} variants for ${esc(group.model)}">${icon(expanded ? 'down' : 'right')}<span>${text}</span></button>`;
}
function table(rows, ruleId) {
  const columns = columnsFor(ruleId);
  const state = ruleState[ruleId];
  const keys = Object.keys(columns).filter(key => key !== 'score');
  return `<div class="scroll"><table class="rankings"><thead><tr><th>Rank</th><th>Model / Agent</th><th>Provider</th><th>HDL</th><th title="Separate planning phase before implementation">Plan</th>${Object.keys(columns).map(key => heading(key, columns, state)).join('')}<th></th></tr></thead><tbody>${rows.map(e => `
    <tr data-id="${e.id}"${e._isVariant ? ' class="variant-row"' : ''}><td>${rank(e.rank)}</td><td><div class="model-cell">${variantToggle(e, ruleId)}<button class="open" aria-haspopup="dialog">${identity(e)}</button></div></td>
    <td>${esc(e.provider ?? '—')}</td><td>${languages[e.language]}</td><td><span class="plan${e.plan_first ? ' enabled' : ''}">${filterLabels.plan_first(e.plan_first)}</span></td>
    <td><div class="score">${metric('score', e.score, ruleId)}<span class="track"><span style="width:${Math.min(100, Math.max(0, e.score))}%"></span></span></div></td>
    ${keys.map(key => valueCell(key, e, ruleId)).join('')}<td>${icon('right')}</td></tr>`).join('')}</tbody></table></div>
    <p class="footnote"><sup class="cache-ratio">%</sup> Superscript in Input tokens is the cache-hit ratio: cached input tokens ÷ total input tokens. Input tokens already include cached tokens; N/A means usage was not recorded.</p>`;
}
function matrix(rows, ruleId) {
  const {tasks, weights} = suiteFor(ruleId);
  return `<div class="scroll"><table class="matrix"><thead><tr><th>Benchmark</th>${rows.map(e => `<th>${modelLabel(e)}<small>${configLabel(e)}</small><small>${esc(e.provider ?? '—')}</small>${variantToggle(e, ruleId, true)}</th>`).join('')}</tr></thead>
    <tbody>${tasks.map(t => `<tr><th>${t}${weights ? ` <small>Weight ${weights[t]}</small>` : ''}</th>${rows.map(e => {
      const r = e.results[t];
      const cell = r.status === 'passed'
        ? `${metric('score', r.score, ruleId)}${budgetFlag(r)}`
        : `${statusCell(r)}${budgetFlag(r)}`;
      return `<td><button data-id="${e.id}" data-task="${t}" style="--weight:${r.score}%" title="${t} · ${esc(e.model)} · ${esc(statusTitle(r))}">${cell}</button></td>`;
    }).join('')}</tr>`).join('')}</tbody></table></div>`;
}
function pageNumbers(totalPages, current) {
  if (totalPages <= 9) return Array.from({length: totalPages}, (_, i) => i + 1);
  const pages = new Set([1, totalPages, current - 1, current, current + 1]
    .filter(n => n >= 1 && n <= totalPages));
  const sorted = [...pages].sort((a, b) => a - b);
  const result = [];
  let previous = 0;
  for (const n of sorted) {
    if (n - previous > 1) result.push('…');
    result.push(n);
    previous = n;
  }
  return result;
}
function pager(ruleId, total) {
  const state = ruleState[ruleId];
  const totalPages = Math.max(1, Math.ceil(total / PAGE_SIZE));
  const buttons = pageNumbers(totalPages, state.pageIndex).map(n => n === '…'
    ? '<span class="ellipsis" aria-hidden="true">…</span>'
    : `<button class="page${n === state.pageIndex ? ' active' : ''}" data-page="${n}" aria-current="${n === state.pageIndex ? 'page' : 'false'}">${n}</button>`).join('');
  return `<nav class="pager" aria-label="Pagination for ${esc(board.rules[ruleId].label)}">
    <span class="pager-info">Page ${state.pageIndex} of ${totalPages} · ${PAGE_SIZE} per page</span>
    <div class="pager-buttons">
      <button class="page-nav" data-page="${Math.max(1, state.pageIndex - 1)}" ${state.pageIndex === 1 ? 'disabled' : ''}>Prev</button>
      ${buttons}
      <button class="page-nav" data-page="${Math.min(totalPages, state.pageIndex + 1)}" ${state.pageIndex === totalPages ? 'disabled' : ''}>Next</button>
    </div>
  </nav>`;
}
function boardHtml(ruleId, query, filters) {
  const rule = board.rules[ruleId];
  const state = ruleState[ruleId];
  const suite = rule.suites[state.preset];
  const entries = suite.entries;
  const visible = entries.map((e, id) => ({...e, id, rank: entries.findIndex(a => a.score === e.score) + 1}))
    .filter(e => `${e.model} ${e.provider ?? ''} ${e.agent}`.toLowerCase().includes(query) && filters.every(k => String(e[k]) === $('#' + k).value));
  if (page === 'leaderboard') visible.sort((a, b) => compareEntries(a, b, state));
  state.visible = visible;
  const groups = groupModels(visible);
  groups.sort((a, b) => compareEntries(a.best, b.best, state) || a.model.localeCompare(b.model));
  state.expandableModels = groups.filter(group => group.variants.length > 1).map(group => group.model);
  const display = [];
  for (const group of groups) {
    const expanded = state.expandedModels.has(group.model);
    const shown = expanded ? group.variants : [group.best];
    shown.forEach((entry, index) => display.push({
      ...entry, _group: group, _isGroupFirst: index === 0, _isVariant: index > 0
    }));
  }
  const totalPages = Math.max(1, Math.ceil(display.length / PAGE_SIZE));
  if (state.pageIndex > totalPages) state.pageIndex = totalPages;
  const rows = display.slice((state.pageIndex - 1) * PAGE_SIZE, state.pageIndex * PAGE_SIZE);
  const collapsed = state.collapsed;
  const header = `<div class="board-head">
    <div><h2 class="board-title">${esc(rule.label)}</h2><p class="board-desc">${esc(rule.description)}</p></div>
    <button class="control collapse" data-collapse="${esc(ruleId)}" aria-expanded="${!collapsed}" aria-controls="board-body-${esc(ruleId)}">${icon(collapsed ? 'down' : 'up')}<span>${collapsed ? 'Expand' : 'Collapse'}</span></button>
  </div>`;
  const presets = Object.entries(rule.suites).map(([key, s]) => `<button data-preset="${key}" aria-pressed="${key === state.preset}">${label(key)} <span>${s.tasks.length}</span></button>`).join('');
  const exportDisabled = visible.length ? '' : 'disabled';
  const allExpanded = state.expandableModels.length > 0 && state.expandableModels.every(model => state.expandedModels.has(model));
  const variantButton = state.expandableModels.length
    ? `<button class="control" data-variants="${esc(ruleId)}" aria-label="${allExpanded ? 'Collapse' : 'Show'} all variants">${icon(allExpanded ? 'up' : 'down')}<span>${allExpanded ? 'Collapse variants' : 'Show all variants'}</span></button>`
    : '';
  const toolbar = `<div class="board-toolbar">
    <div class="presets" role="group" aria-label="Benchmark suite for ${esc(rule.label)}">${presets}</div>
    <div class="tools">${variantButton}<button class="control" data-export="${esc(ruleId)}" ${exportDisabled} aria-label="Export ${esc(rule.label)} CSV" title="Export CSV">${icon('download')}<span>Export CSV</span></button></div>
  </div>`;
  let content;
  if (!visible.length) {
    content = `<div class="empty">${entries.length ? 'No matching models. <button class="link clear-filters">Clear search and filters</button>' : 'No results published for this flow and suite yet.'}</div>`;
  } else {
    const visibleModels = new Set(visible.map(entry => entry.model)).size;
    const allModels = new Set(entries.map(entry => entry.model)).size;
    const grid = page === 'benchmarks' ? matrix(rows, ruleId) : table(rows, ruleId);
    content = `${grid}<div class="summary"><span>${visibleModels} of ${allModels} models · ${visible.length} of ${entries.length} configurations${display.length < visible.length ? ` · ${display.length} shown` : ''}</span><span>${page === 'benchmarks' ? 'CFU Score · Select a cell for details' : 'Select a model for per-benchmark results'}</span></div>${pager(ruleId, display.length)}`;
  }
  return `<section class="card board" data-board="${esc(ruleId)}" id="board-${esc(ruleId)}">${header}
    <div class="board-body" id="board-body-${esc(ruleId)}" ${collapsed ? 'hidden' : ''}>${toolbar}${content}</div>
  </section>`;
}
function render() {
  const query = $('#search').value.trim().toLowerCase();
  const filters = filterKeys.filter(k => $('#' + k).value);
  $('#count').textContent = filters.length || '';
  const shortLabels = {naive_yosys: 'Naive Yosys', vivado: 'Vivado'};
  $('#meta-rule').textContent = board.rule_order.map(id => shortLabels[id] ?? board.rules[id].label).join(' / ');
  $('#boards').innerHTML = board.rule_order.map(id => boardHtml(id, query, filters)).join('');
}
function details(id, task, ruleId) {
  const rule = board.rules[ruleId];
  const state = ruleState[ruleId];
  const e = rule.suites[state.preset].entries[id];
  const taskKeys = taskColumns[rule.kind];
  const taskCells = Object.entries(e.results).map(([name, r]) => `<tr class="${name === task ? 'selected' : ''}"><td>${name}</td><td class="${r.status === 'passed' ? 'pass' : 'fail'}">${statusCell(r)}${r.status === 'passed' ? '' : budgetFlag(r)}</td>${taskKeys.map(k => {
    const value = k === 'input_tokens'
      ? inputTokens(r.input_tokens, r.cached_input_tokens, r.cache_ratio)
      : metric(k, r[k], ruleId);
    return `<td>${value}${k === 'score' && r.status === 'passed' ? budgetFlag(r) : ''}</td>`;
  }).join('')}</tr>`).join('');
  const stats = [
    `<strong>${label(state.preset)} · ${metric('score', e.score, ruleId)} pts</strong>`,
    `<span>${metric('passed', e.passed, ruleId)} passed</span>`,
    ...(rule.kind === 'vivado'
      ? [`<span>median Fmax ${metric('fmax_mhz', e.fmax_mhz, ruleId)}</span>`, `<span>median Area ${metric('area_score', e.area_score, ruleId)}</span>`] : []),
    `<span>${inputTokens(e.input_tokens, e.cached_input_tokens, e.cache_ratio)} input tokens</span>`,
    `<span>${metric('output_tokens', e.output_tokens, ruleId)} output tokens</span>`,
    `<span>${metric('cost', e.cost, ruleId)} total</span>`,
    `<span>${metric('average', e.average, ruleId)} / bench</span>`
  ].join('');
  $('#identity').innerHTML = `<div id="detail-name">${identity(e, true)}</div>`;
  $('#breakdown').innerHTML = `<div class="stats">${stats}</div>
    <div class="scroll"><table><thead><tr><th>Benchmark</th><th>Status</th>${taskKeys.map(k => `<th>${taskHeaders[k] ?? k}</th>`).join('')}</tr></thead><tbody>${taskCells}</tbody></table></div>`;
  $('#detail').showModal();
  $('#detail').scrollTop = 0;
  $('.selected')?.scrollIntoView({block: 'center'});
}
function exportCSV(ruleId) {
  const rule = board.rules[ruleId];
  const state = ruleState[ruleId];
  const columns = columnsFor(ruleId);
  const taskCols = rule.kind === 'vivado'
    ? ['raw_speedup', 'effective_speedup', 'fmax_mhz', 'freq_factor', 'setup_slack_ns',
       'hold_slack_ns', 'area_score', 'lut', 'ff', 'bram_36k', 'dsp']
    : ['speedup', 'num_cells'];
  const header = ['source', 'suite', 'rule', 'rank', 'model', 'provider', ...filterKeys, ...Object.keys(columns), 'task', 'status', 'task_reason', 'task_score', 'task_budget_exhausted', 'task_forced_grade', 'task_grade_trigger', ...taskCols, 'task_input_tokens', 'task_output_tokens', 'task_cost_usd', 'cached_input_tokens', 'cache_ratio', 'task_cached_input_tokens', 'task_cache_ratio'];
  const rows = [header];
  for (const e of state.visible) for (const [t, r] of Object.entries(e.results)) {
    const taskValues = rule.kind === 'vivado'
      ? [r.raw_speed, r.speed, r.fmax_mhz, r.freq_factor, r.setup_slack_ns, r.hold_slack_ns,
         r.area_score, r.lut, r.ff, r.bram_36k, r.dsp]
      : [r.speed, r.cells];
    rows.push(['reviewed', state.preset, rule.label, e.rank, e.model, e.provider ?? '', ...filterKeys.map(k => e[k]), ...Object.keys(columns).map(k => e[k]), t, r.status, r.reason ?? '', r.score, r.budget_exhausted === true, r.forced_grade === true, r.grade_trigger ?? '', ...taskValues, r.input_tokens, r.output_tokens, r.cost, e.cached_input_tokens, e.cache_ratio, r.cached_input_tokens, r.cache_ratio]);
  }
  const quote = v => '"' + String(v ?? '').replace(/^\s*[=+@-]/, "'$&").replaceAll('"', '""') + '"';
  const csv = rows.map(row => row.map(quote).join(',')).join('\r\n');
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([csv], {type: 'text/csv;charset=utf-8'}));
  a.download = `cfugym-${state.preset}-${rule.id}.csv`;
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
  $('#dashboard').hidden = page === 'methodology';
  $('#method').hidden = page !== 'methodology';
  $('#detail').close();
  for (const id of board.rule_order) ruleState[id].pageIndex = 1;
  render();
  window.scrollTo(0, 0);
}
function theme(dark) {
  document.documentElement.classList.toggle('dark', dark);
  $('#theme').innerHTML = icon(dark ? 'sun' : 'moon');
  $('#theme').setAttribute('aria-pressed', dark);
}
for (const k of filterKeys) {
  const choices = new Set(board.rule_order.flatMap(id => Object.values(board.rules[id].suites)
    .flatMap(s => s.entries.map(e => e[k]))));
  const select = $('#' + k);
  select.add(new Option('All', ''));
  choices.forEach(v => select.add(new Option(filterLabels[k](v), String(v))));
  select.onchange = () => {
    for (const id of board.rule_order) ruleState[id].pageIndex = 1;
    render();
  };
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
const naiveRule = board.rules.naive_yosys;
const vivadoRule = board.rules.vivado;
const weightsText = Object.entries((naiveRule?.suites.mini ?? board.rules[board.rule_order[0]].suites.mini).weights ?? {})
  .map(([t, w]) => `${t} (${w})`).join(', ');
$('#weights').textContent = weightsText;
if (naiveRule) $('#naive-formula').textContent = naiveRule.score_formula;
if (vivadoRule) {
  $('#vivado-formula').textContent = vivadoRule.score_formula;
  $('#fmax-cap').textContent = `${(vivadoRule.fmax_gain_cap * 100).toFixed(0)}%`;
  $('#area-half').textContent = vivadoRule.area_half_points;
  $('#area-weights').textContent = Object.entries(vivadoRule.area_weights)
    .map(([key, weight]) => `${key} ${weight}`).join(' · ');
  $('#part-capacities').textContent = Object.entries(vivadoRule.part_capacities)
    .map(([part, values]) => `${part}: ` + Object.entries(values)
      .map(([key, capacity]) => `${key} ${capacity.toLocaleString('en-US')}`).join(' / ')).join('; ');
}
$('#dashboard').onclick = event => {
  const action = event.target.closest('button, tr[data-id]');
  if (!action) return;
  if (action.id === 'reset' || action.classList.contains('clear-filters')) {
    $('#search').value = '';
    filterKeys.forEach(k => { $('#' + k).value = ''; });
    for (const id of board.rule_order) ruleState[id].pageIndex = 1;
    render();
    return;
  }
  const boardEl = action.closest('.board');
  const rid = boardEl?.dataset.board;
  if (action.dataset.collapse) {
    ruleState[rid].collapsed = !ruleState[rid].collapsed;
    render();
    return;
  }
  if (!rid) return;
  if (action.dataset.expand) {
    const state = ruleState[rid];
    const model = action.dataset.expand;
    if (state.expandedModels.has(model)) state.expandedModels.delete(model);
    else state.expandedModels.add(model);
    render();
    return;
  }
  if (action.dataset.variants) {
    const state = ruleState[rid];
    const allExpanded = state.expandableModels.length > 0
      && state.expandableModels.every(model => state.expandedModels.has(model));
    state.expandedModels = new Set(allExpanded ? [] : state.expandableModels);
    render();
    return;
  }
  if (action.dataset.preset) {
    ruleState[rid].preset = action.dataset.preset;
    ruleState[rid].pageIndex = 1;
    render();
    return;
  }
  if (action.dataset.page) {
    ruleState[rid].pageIndex = Number(action.dataset.page);
    render();
    return;
  }
  if (action.dataset.export) {
    exportCSV(rid);
    return;
  }
  if (action.dataset.sort) {
    const state = ruleState[rid];
    state.order = state.sortKey === action.dataset.sort
      ? -state.order
      : ['cost', 'average', 'cells', 'input_tokens', 'output_tokens', 'fmax_mhz', 'area_score'].includes(action.dataset.sort) ? 1 : -1;
    state.sortKey = action.dataset.sort;
    state.pageIndex = 1;
    render();
    document.querySelector(`[data-board="${rid}"] [data-sort="${action.dataset.sort}"]`)?.focus({preventScroll: true});
    return;
  }
  const row = action.closest('[data-id]');
  if (row) details(row.dataset.id, row.dataset.task, rid);
};
$('#filters').onclick = () => {
  $('#panel').hidden = !$('#panel').hidden;
  $('#filters').setAttribute('aria-expanded', !$('#panel').hidden);
};
$('#search').oninput = () => {
  for (const id of board.rule_order) ruleState[id].pageIndex = 1;
  render();
};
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
