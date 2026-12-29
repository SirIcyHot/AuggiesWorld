/* The page: six tabs over one run's exported JSON, and the Run button.
 *
 * Rendering is read-only -- it draws whatever `ui/runs/` holds. Solving is
 * the Solver tab's form: it posts a config, the server starts a subprocess,
 * and the page follows its log until a run folder appears and loads itself.
 * Editable parameter cells come next; the grid already carries the contested
 * flags they need.
 */

import { lineChart, seriesTable, seriesCsv, formatValue, hideTooltip }
  from './chart.js';

const TABS = ['flowsheet', 'units', 'streams', 'plots', 'assumptions', 'solver'];

/* Colour follows the entity. Species: the four the flowsheet scripts fix
 * (Flowsheet.SPECIES_COLORS). Everything else is a solvent or an
 * intermediate -- context, drawn as a single-series small multiple in one
 * ink, which needs no categorical slot at all. Eleven species carry flow in
 * this plant and eleven distinguishable hues do not exist, so the ones that
 * matter keep theirs and the rest are faceted instead of cycled. */
const SPECIES_COLOUR = {
  F: 'var(--species-F)', D: 'var(--species-D)',
  E: 'var(--species-E)', J: 'var(--species-J)',
};
const UNIT_ORDER = ['CR01H', 'CR02H', 'D02H', 'D01H', 'CR02R', 'D01R',
  'D02R', 'D03R'];
const unitColour = name => {
  const index = UNIT_ORDER.indexOf(name);
  return index < 0 ? 'var(--ink-series)' : `var(--unit-${index + 1})`;
};

const state = {
  tab: 'flowsheet', runs: [], runId: null, data: null,
  models: [], plant: null, unit: null, grams: true, logY: false,
  tableView: false,
  /* The Run form, and the solve it is watching. `form` survives a tab
   * change, so a long solve can be left running while you read the streams
   * of the run before it. */
  form: null, job: null, plan: null, poll: null,
  /* Pending edits: {"D01R.ANTISOLVENT_FLOW": 0.0076}. They live here, not
   * in the run, until a solve is started with them. */
  overrides: {}, registry: null, checked: null, checking: null,
  showAll: false, offline: false, baseline: null, diff: null,
};

const $ = selector => document.querySelector(selector);
const make = (tag, className, text) => {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
};

async function getJSON(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  return response.json();
}

async function postJSON(url, body) {
  const response = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body || {}),
  });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(payload.error || `${url}: ${response.status}`);
  }
  return payload;
}

/* ------------------------------------------------------------- startup */
async function start() {
  /* Two ways in. Served by ui.server, the page fetches; exported by
   * ui.standalone, everything it would have fetched is already in a
   * script tag, and the parts that need a server are hidden rather than
   * left to fail at the first click. */
  const inlined = document.getElementById('inlined-run');
  if (inlined) return startOffline(JSON.parse(inlined.textContent));

  const [registry, plant] = await Promise.all([
    getJSON('/api/models'),
    getJSON('/api/flowsheet'),
  ]);
  state.models = registry.models;
  state.integrators = registry.integrators;
  state.defaultModel = registry.default_model;
  state.plant = plant;
  await refreshRuns();
  wireChrome();
  show(location.hash.replace('#', '') || 'flowsheet');
}

function startOffline(data) {
  state.offline = true;
  state.exported = data.exported || '';
  state.uiCommit = data.ui_commit || '';
  state.uiDirty = !!data.ui_dirty;
  state.models = data.models;
  state.plant = data.plant;
  state.registry = data.registry;
  state.data = data.run;
  state.runId = (data.run.run || {}).id || 'exported';
  state.runs = [{ id: state.runId, model: (data.run.run || {}).model,
    label: (data.run.run || {}).label || '', source: 'exported' }];
  /* loadRun picks the first unit; offline there is no loadRun, and
   * without this the Unit ops tab is a row of buttons and nothing else. */
  state.unit = Object.keys(data.run.units?.units || {})[0] || null;

  const picker = $('#run-picker');
  picker.textContent = '';
  const option = make('option', null, state.runId);
  picker.appendChild(option);
  picker.disabled = true;
  $('#refresh').hidden = true;
  $('#export').hidden = true;
  $('#baseline-picker').hidden = true;
  document.querySelector('label[for="baseline-picker"]').hidden = true;
  setSummary();

  for (const tab of TABS) {
    $(`#tab-${tab}`).addEventListener('click', () => show(tab));
  }
  $('#theme').addEventListener('click', toggleTheme);
  addEventListener('scroll', hideTooltip, { passive: true });
  addEventListener('click', () => {
    for (const open of document.querySelectorAll(
      '.info[aria-expanded="true"]')) {
      open.setAttribute('aria-expanded', 'false');
    }
  });
  show(location.hash.replace('#', '') || 'flowsheet');
}

function runLabel(run) {
  return `${run.id.startsWith('imported') ? 'saved' : run.id.slice(9, 15)}`
    + `  ${run.model}`
    + (run.runtime_s ? `  ${(run.runtime_s / 3600).toFixed(1)} h` : '')
    + (run.status === 'ok' ? '' : `  [${run.status}]`)
    + (Object.keys(run.overrides || {}).length
      ? `  (${Object.keys(run.overrides).length} edits)` : '')
    + (run.label ? `  ${run.label}` : '');
}

async function refreshRuns() {
  state.runs = (await getJSON('/api/runs')).runs;
  const picker = $('#run-picker');
  picker.textContent = '';
  for (const run of state.runs) {
    const option = make('option', null, runLabel(run));
    option.value = run.id;
    picker.appendChild(option);
  }
  if (!state.runs.length) {
    $('#run-summary').textContent = 'no runs yet';
    return;
  }
  const wanted = state.runs.some(r => r.id === state.runId)
    ? state.runId : state.runs[0].id;
  picker.value = wanted;
  /* After loadRun, not before: fillBaselinePicker leaves out the run
   * being viewed, and until loadRun sets state.runId there is nothing to
   * leave out -- so the list would offer a run against itself. */
  await loadRun(wanted);
}

async function loadRun(id) {
  state.runId = id;
  if (state.baseline === id) {
    state.baseline = null;
    state.diff = null;
  }
  state.data = await getJSON(`/api/runs/${encodeURIComponent(id)}`);
  await loadRegistry();
  setSummary();
  fillBaselinePicker();
  if (!state.unit || !(state.data.units?.units || {})[state.unit]) {
    state.unit = Object.keys(state.data.units?.units || {})[0] || null;
  }
  render();
}

function toggleTheme() {
  const now = document.documentElement.dataset.theme === 'dark'
    ? 'light' : 'dark';
  document.documentElement.dataset.theme = now;
  $('#theme').textContent = now === 'dark' ? 'Light' : 'Dark';
}

function wireChrome() {
  for (const tab of TABS) {
    $(`#tab-${tab}`).addEventListener('click', () => show(tab));
  }
  $('#run-picker').addEventListener('change',
    event => loadRun(event.target.value).then(render));
  $('#refresh').addEventListener('click', refreshRuns);
  $('#baseline-picker').addEventListener('change',
    event => setBaseline(event.target.value));
  $('#export').addEventListener('click', () => {
    location.href = `/api/export/${encodeURIComponent(state.runId)}.html`;
  });
  $('#theme').addEventListener('click', toggleTheme);
  addEventListener('scroll', hideTooltip, { passive: true });
  addEventListener('click', () => {
    for (const open of document.querySelectorAll(
      '.info[aria-expanded="true"]')) {
      open.setAttribute('aria-expanded', 'false');
    }
  });
}

function show(tab) {
  if (!TABS.includes(tab)) tab = 'flowsheet';
  state.tab = tab;
  location.hash = tab;
  for (const name of TABS) {
    $(`#panel-${name}`).hidden = name !== tab;
    $(`#tab-${name}`).setAttribute('aria-selected', String(name === tab));
  }
  render();
}

function render() {
  if (!state.data) return;
  ({
    flowsheet: renderFlowsheet, units: renderUnits, streams: renderStreams,
    plots: renderPlots, assumptions: renderAssumptions, solver: renderSolver,
  })[state.tab]();
}

/* ------------------------------------------------------- scale helpers */
const scale = () => (state.grams ? 1e3 : 1);
const flowUnit = () => (state.grams ? 'g/s' : 'kg/s');
const flow = value => formatValue((value || 0) * scale(), 4);

/* --------------------------------------------------------- 1 flowsheet */
function renderFlowsheet() {
  const host = $('#panel-flowsheet');
  host.textContent = '';
  const streams = state.data.streams?.streams || {};
  const assumptions = state.data.assumptions?.written || {};
  const unitKinds = assumptions.units || {};

  const intro = make('p', 'note',
    'The plant as the repository\'s own maps draw it. The filters are '
    + 'steady-state splits evaluated inside a link, not vessels, so they are '
    + 'drawn dashed; each wash block is a dissolver plus a filter, reported '
    + 'as one block. Click a block for its unit ops.');
  host.appendChild(intro);

  const grid = make('div', 'plant');
  const byPosition = new Map();
  for (const block of state.plant.blocks) {
    byPosition.set(`${block.row},${block.column}`, block);
  }
  for (let row = 0; row < state.plant.rows; row += 1) {
    for (let column = 0; column < state.plant.columns; column += 1) {
      const block = byPosition.get(`${row},${column}`);
      const card = block ? blockCard(block, streams, unitKinds) : make('div');
      if (block && column === state.plant.columns - 1) {
        card.classList.add('last-in-row');
      }
      grid.appendChild(card);
    }
  }
  host.appendChild(grid);

  const wrap = state.plant.edges.find(e => e.wrap);
  if (wrap) {
    host.appendChild(make('p', 'note',
      `${wrap.from} discharges to ${wrap.to} (the stream "${wrap.stream}"), `
      + 'which is the wrap from the top row to the bottom one.'));
  }
  host.appendChild(balancePanel());
}

function blockCard(block, streams, unitKinds) {
  const card = make('button', `block ${block.kind}`
    + (block.product ? ' product' : ''));
  card.appendChild(make('b', null, block.title));
  card.appendChild(make('span', 'sub', block.subtitle));

  const outlet = streams[block.outlet];
  const flows = make('div', 'flows');
  if (outlet) {
    flows.appendChild(make('div', null,
      `out ${flow(outlet.total)} ${flowUnit()}`));
    if (outlet.crystals > 0) {
      flows.appendChild(make('div', null,
        `solid ${flow(outlet.crystals)}`));
    }
    flows.appendChild(make('div', null, `${outlet.temp.toFixed(1)} K`));
  }
  card.appendChild(flows);

  for (const unit of block.units) {
    const kind = unitKinds[unit];
    if (!kind) continue;
    const badge = make('span', 'badge', `${unit}: ${kind.kind_label}`);
    badge.style.color = kind.colour;
    card.appendChild(badge);
  }
  if (block.feeds.length) {
    card.appendChild(make('div', 'side', `in: ${block.feeds.join(', ')}`));
  }
  if (block.waste) {
    const waste = streams[block.waste];
    card.appendChild(make('div', 'side',
      `off: ${block.waste}${waste ? ` ${flow(waste.total)}` : ''}`));
  }
  card.addEventListener('click', () => {
    if (block.units.length) {
      state.unit = block.units[0];
      show('units');
    }
  });
  return card;
}

function balancePanel() {
  const panel = make('div', 'panel');
  panel.appendChild(heading('Mass closure at the final time',
    'in minus out per unit, from the stream table. A gap is not '
    + 'necessarily an error: a vessel still filling holds mass back, so '
    + 'read it with the settling column on the Plots tab.'));
  const balances = state.data.streams?.balances || {};
  const table = make('table');
  table.appendChild(headerRow(['unit', `in [${flowUnit()}]`,
    `out [${flowUnit()}]`, 'gap', 'relative', '']));
  const body = make('tbody');
  for (const [unit, entry] of Object.entries(balances)) {
    const row = make('tr');
    row.appendChild(make('th', null, unit));
    row.appendChild(numeric(entry.in * scale()));
    row.appendChild(numeric(entry.out * scale()));
    row.appendChild(numeric(entry.gap * scale()));
    row.appendChild(numeric(entry.relative * 100, '%'));
    const size = Math.abs(entry.relative);
    const cell = make('td');
    cell.appendChild(flagFor(size < 0.005 ? 'good' : size < 0.02 ? 'warn' : 'bad',
      size < 0.005 ? 'closed' : size < 0.02 ? 'loose' : 'open'));
    row.appendChild(cell);
    body.appendChild(row);
  }
  table.appendChild(body);
  panel.appendChild(table);
  return panel;
}

/* An annotation beside a value.
 *
 * Plain text, not a coloured pill. A pill reads as a verdict the page
 * has already reached -- green good, amber careful -- and on a page
 * whose job is to show what the model did, the reader should reach it.
 * The words stay; the oval and the status colour go. `kind` is kept in
 * the signature and ignored, so a caller still says what it means and
 * the judgement can come back in one place if it is ever wanted.
 *
 * The one exception is the proof column of Settings in <unit>.py,
 * which uses badge() below: there the pill is not a verdict about the
 * chemistry but a property of the row you are about to type into --
 * whether your edit will reach the solver at all -- and it has to be
 * scannable down a column of forty. */
function flagFor(kind, text) {               // eslint-disable-line no-unused-vars
  return make('span', 'annot', text);
}


function badge(kind, text) {
  return make('span', `flag ${kind}`, text);
}

function transferLaw(note) {
  /* What this row is actually telling you.
   *
   * It used to read "exponential", then "exponential -- first order in
   * the moving mass", with the rest in a title= tooltip nobody opens.
   * The word is useless without the thing it is the law OF, so say that
   * first: it is what moves mass between the solid and the liquid in a
   * model that has no population balance. */
  const law = note.transfer_law;
  if (!law) return '--';
  const k = note.transfer_rate;
  const forms = {
    exponential: [
      'first order in the moving mass',
      `rate = ${k ?? 'k'} /s x m x f`,
      'With the driving force f held, m decays exponentially, so a '
      + 'vessel holds roughly 1/k seconds of its solid feed. Not faster '
      + 'than about 1 /s: PharmaPy\u2019s positivity limiter looks one '
      + 'second ahead, and above that it engages on every evaluation and '
      + 'the solver chatters.'],
    linear: [
      'zero order in the moving mass',
      'rate = k x f x m / (m + m_half)',
      'A constant rate at full driving force, so m falls linearly, eased '
      + 'to zero over the last m_half to keep the rate smooth as the '
      + 'solid empties. k has to exceed the solid fed to the vessel, or '
      + 'that solid piles up.'],
  };
  const [order, formula, why] = forms[law] || [law, '', ''];

  const pop = make('span');
  const para = (text, cls) => pop.appendChild(make('span', cls || 'pop-p',
                                                   text));
  para('This model has no population balance. Instead one rate law moves '
       + 'mass between the solid and the liquid in each vessel, and stops '
       + 'at that unit\u2019s own solubility. The transfer law is that '
       + 'rate law.');
  para(formula, 'pop-formula');
  para('m is the mass free to move \u2014 the solid held when dissolving, '
       + 'the dissolved mass when crystallizing.');
  para('f is the driving force, clipped to [0, 1]: 1 - S/S_sat when '
       + 'dissolving and 1 - S_sat/S when crystallizing. It is zero at '
       + 'saturation, which is what makes the transfer stop there rather '
       + 'than run on.');
  para(why);
  para('Both forms are linear in f, so the liquid reaches saturation the '
       + 'same way either way. They differ only in how the solid empties. '
       + 'PharmaPy\u2019s DirectTransfer has a constant rate and a '
       + 'first-order one natively, but neither stops at a solubility, so '
       + 'these are applied in med/Sequential/Flowsheet.transfer_rate.');

  const span = make('span');
  span.appendChild(document.createTextNode(
    `${law}: ${order}, stopping at saturation`));
  span.appendChild(info('the transfer law', pop));
  return span;
}

function heading(title, explanation, level = 'h2') {
  /* A heading with its explanation folded into an (i).

   * The explanations are worth keeping -- several of them are the only
   * place a number's caveat is written down -- but printed under every
   * heading they push the data below the fold and get skimmed past by
   * the third visit. Behind an (i) they are one hover away and nowhere
   * near the numbers.
   *
   * Hover alone would hide them from a keyboard and from a touch
   * screen, so the (i) is a real button: hover opens it, and so do
   * click, Enter and Space. */
  const host = make(level, 'with-info');
  host.appendChild(document.createTextNode(title));
  if (!explanation) return host;

  host.appendChild(info(title, explanation));
  return host;
}


function info(about, explanation) {
  /* The (i) on its own, so a table cell or a value can carry the same
   * affordance a heading does. A title= tooltip cannot: it is slow,
   * it is invisible on a touch screen, and nobody finds it. */
  const wrap = make('span', 'info-wrap');
  const button = make('button', 'info', 'i');
  button.type = 'button';
  button.setAttribute('aria-expanded', 'false');
  button.setAttribute('aria-label', `about: ${about}`);
  const pop = make('span', 'info-pop');
  if (explanation instanceof Node) pop.appendChild(explanation);
  else pop.textContent = explanation;
  pop.setAttribute('role', 'tooltip');
  button.addEventListener('click', event => {
    event.stopPropagation();
    const open = button.getAttribute('aria-expanded') === 'true';
    for (const other of document.querySelectorAll('.info[aria-expanded]')) {
      other.setAttribute('aria-expanded', 'false');
    }
    button.setAttribute('aria-expanded', String(!open));
    if (!open) positionPop(wrap);
  });
  // Hover and keyboard open it through CSS alone, so the side has to
  // be chosen before either can show it.
  wrap.addEventListener('pointerenter', () => positionPop(wrap));
  button.addEventListener('focus', () => positionPop(wrap));
  wrap.append(button, pop);
  return wrap;
}

/* A definition value that may be a Node.
 *
 * String(node) is "[object HTMLSpanElement]", which is what the
 * Transfer law row printed once its value grew a tooltip. */
function dd(value) {
  const cell = make('dd');
  if (value instanceof Node) cell.appendChild(value);
  else cell.appendChild(document.createTextNode(
    value === null || value === undefined ? '--' : String(value)));
  return cell;
}


/* Which side of the i the popover opens on.
 *
 * It opens to the right. If that would cross the right edge of the
 * window it flips to the left of the i instead; if the left has no room
 * either the stylesheet's narrow-window rule drops it under the
 * heading. Measured at the moment it opens, because the same heading
 * sits at different distances from the edge as the window resizes.
 */
function positionPop(wrap) {
  wrap.classList.remove('flip', 'below');
  const pop = wrap.querySelector('.info-pop');
  if (!pop) return;
  pop.style.marginLeft = '';

  // Measure while it is laid out but before anyone sees it.
  const shown = getComputedStyle(pop).display !== 'none';
  if (!shown) pop.style.display = 'block';
  const margin = 8;
  const fits = () => {
    const box = pop.getBoundingClientRect();
    return box.left >= margin && box.right <= window.innerWidth - margin;
  };

  // Right of the i; failing that, left of it; failing that, under the
  // heading, slid along by however much it still overhangs. The last
  // step is what a pure-CSS rule cannot do: how far a given (i) sits
  // from the edge depends on the length of its heading.
  if (!fits()) {
    wrap.classList.add('flip');
    if (!fits()) {
      wrap.classList.remove('flip');
      wrap.classList.add('below');
      const box = pop.getBoundingClientRect();
      const over = box.right - (window.innerWidth - margin);
      if (over > 0) pop.style.marginLeft = `${-Math.ceil(over)}px`;
    }
  }
  if (!shown) pop.style.display = '';
}


function headerRow(labels) {
  /* A label may be a string, or [text, class] when its column needs an
   * alignment of its own -- the class goes on the <th> as well as the
   * <td>, because a header that does not share its column's alignment
   * sits over the wrong edge of it. */
  const head = make('thead');
  const row = make('tr');
  for (const label of labels) {
    row.appendChild(Array.isArray(label)
      ? make('th', label[1], label[0]) : make('th', null, label));
  }
  head.appendChild(row);
  return head;
}

function numeric(value, suffix = '') {
  const cell = make('td', 'num',
    value === null || value === undefined ? '--'
      : formatValue(value, 4) + suffix);
  if (!value) cell.classList.add('zero');
  return cell;
}

/* ------------------------------------------------------------- 2 units */
function renderUnits() {
  const host = $('#panel-units');
  host.textContent = '';
  if (!state.offline) host.appendChild(editsBar());
  const units = state.data.units?.units || {};
  const names = Object.keys(units);
  if (!names.length) {
    host.appendChild(make('p', 'empty', 'this run exported no unit detail'));
    return;
  }

  const tabs = make('div', 'unit-tabs');
  for (const name of names) {
    const button = make('button', null, name);
    button.setAttribute('aria-pressed', String(name === state.unit));
    button.addEventListener('click', () => { state.unit = name; renderUnits(); });
    tabs.appendChild(button);
  }
  const bar = make('div', 'row');
  const everything = make('button', 'ghost',
    'Download every unit\u2019s settings as CSV');
  everything.addEventListener('click', () => download(
    `${state.runId}-units.csv`, unitsCsv(units)));
  bar.appendChild(everything);
  bar.appendChild(make('span', 'note',
    'Every constant of every unit in one file, with where each came from '
    + 'and whether it is proved to reach the solver \u2014 the sheet to '
    + 'paste into a report appendix.'));
  host.appendChild(bar);
  host.appendChild(tabs);

  const unit = units[state.unit];
  if (!unit) return;

  const summary = make('div', 'panel');
  summary.appendChild(make('h2', null,
    `${state.unit} — ${unit.class}`));
  const kv = make('dl', 'kv');
  const pairs = [
    ['PharmaPy class', `${unit.class} (${unit.module})`],
    ['Solid species', unit.solids.length ? unit.solids.join(', ') : 'none'],
    ['Phases', unit.phases.map(p => p.family).join(' + ')],
    ['Reactions', unit.reactions
      ? `${unit.reactions.count} in the liquid — written out below`
      : 'none'],
    ['Jacket', unit.utility
      ? `${unit.utility.class}, ${formatValue(unit.utility.mass_flow)} kg/s `
        + `at ${formatValue(unit.utility.temp_in, 5)} K`
      : 'none'],
  ];
  for (const [key, value] of pairs) {
    kv.appendChild(make('dt', null, key));
    kv.appendChild(make('dd', null, value));
  }
  summary.appendChild(kv);
  host.appendChild(summary);

  host.appendChild(kineticsPanel(unit));
  // Directly above the constants it is quoting, not up in the header
  // where it was a single unreadable line.
  if (unit.reactions) host.appendChild(reactionsPanel(unit));
  // What the vessel is, before the flat list of everything its script
  // defines: the summary reads first and the reference reads second.
  host.appendChild(settingsPanel(unit));
  host.appendChild(constantsPanel(unit));
}

function reactionsPanel(unit) {
  /* The reactions, written out. This used to be one line in the header
   * -- "3 in the liquid, k_1 = ..., k_2 = ..." -- which gave you the
   * numbers and not the chemistry, and labelled the activation energies
   * k_2 because that is what PharmaPy calls them when there are three
   * reactions. */
  const rxn = unit.reactions;
  const panel = make('div', 'panel');
  panel.appendChild(heading(
    `Reactions in ${state.unit} (${rxn.count} in the liquid)`,
    'Read off the kinetics object the solver calls. The exponents are '
    + 'params_f, which is what PharmaPy integrates — not the '
    + 'stoichiometry, which it uses only when the script gives no '
    + 'orders. The rate constant and the activation energy are phi_1 '
    + 'and phi_2, the two the temperature term actually uses, rather '
    + 'than the keys of the params dict: those are named k_1 and '
    + 'E_{a, 1} for one reaction and k_1 and k_2 for three, where the '
    + 'second is the activation energies.'));

  const table = make('table', 'prose');
  table.appendChild(headerRow(['#', 'stoichiometry', 'rate law',
    ['k at T_ref', 'num'], ['Ea [J/mol]', 'num'],
    ['ΔH [J/mol]', 'num']]));
  const body = make('tbody');
  for (const one of rxn.reactions) {
    const row = make('tr');
    row.appendChild(make('th', null, String(one.n)));

    const eq = make('td');
    eq.appendChild(make('span', null, one.equation));
    if (one.non_elementary) {
      const flag = flagFor('warn', 'not elementary');
      flag.title =
        'The rate exponents are not the stoichiometric coefficients. '
        + `Stoichiometry: ${one.equation}. Rate: ${one.rate_law}. That `
        + 'is a modelling choice in the unit script, not an error — but '
        + 'it means you cannot read the order off the arrow.';
      eq.append(' ', flag);
    }
    row.appendChild(eq);

    row.appendChild(make('td', null, one.rate_law));
    row.appendChild(numeric(one.k_ref));
    row.appendChild(numeric(one.ea));
    row.appendChild(numeric(one.delta_h));
    body.appendChild(row);
  }
  table.appendChild(body);
  panel.appendChild(table);

  const kv = make('dl', 'kv');
  for (const [key, value] of [
    ['Rate expression', rxn.arrhenius],
    ['k quoted at', `${rxn.temp_ref} K`],
    ['ΔH quoted at', `${rxn.heat_ref} K`],
    ['Species in the matrix', (rxn.species || []).join(', ') || '--'],
  ]) {
    kv.appendChild(make('dt', null, key));
    kv.appendChild(dd(value));
  }
  panel.appendChild(kv);
  return panel;
}

function kineticsPanel(unit) {
  const panel = make('div', 'panel');
  panel.appendChild(heading('Kinetics, as the vessel was built',
    'Read off the built vessel rather than off the script, so this is '
    + 'what the solver was given -- including anything the model rewrote '
    + 'on import.'));

  const laws = unit.transfer_laws;
  if (laws && laws.length) {
    panel.appendChild(heading(
      'Two-way DirectTransfer (this model has no population balances)',
      'Each species moves between the liquid and one lumped solid at a '
      + 'rate set by the transfer law on the Solver tab, stopping at '
      + 'this unit\u2019s own solubility expression rather than at a '
      + 'fixed equilibrium. S / S_sat below 1 means the liquid is '
      + 'undersaturated and solid is dissolving; above 1 it is '
      + 'supersaturated and solid is forming.', 'h3'));
    const table = make('table');
    table.appendChild(headerRow(['species', 'crystallizes', 'dissolves',
      'S / S_sat at the last evaluation']));
    const body = make('tbody');
    for (const law of laws) {
      const row = make('tr');
      row.appendChild(make('th', null, law.species));
      row.appendChild(make('td', null, law.crystallizes ? 'yes' : '--'));
      row.appendChild(make('td', null, law.dissolves ? 'yes' : '--'));
      row.appendChild(numeric(law.s_over_s_sat));
      body.appendChild(row);
    }
    table.appendChild(body);
    panel.appendChild(table);
  }

  const solidPhases = unit.phases.filter(p => p.kinetics.length);
  if (!solidPhases.length && !(laws || []).length) {
    panel.appendChild(make('p', 'note',
      'This vessel carries no kinetic mechanism of its own.'));
    return panel;
  }
  for (const phase of solidPhases) {
    panel.appendChild(make('h3', null,
      `solid ${phase.index}: ${phase.species.join(', ') || 'mass solid'}`
      + (phase.grid
        ? ` — grid ${phase.grid.cells} cells, ${phase.grid.start_um}`
          + `–${phase.grid.stop_um} um, step ${phase.grid.step_um}`
        : '')));
    const table = make('table');
    table.appendChild(headerRow(['mechanism', 'parameters', 'active']));
    const body = make('tbody');
    for (const mechanism of phase.kinetics) {
      const row = make('tr');
      row.appendChild(make('th', null, mechanism.title));
      const text = mechanism.params.map((value, i) =>
        `${mechanism.labels[i] || `p${i}`} = ${formatValue(value, 5)}`
      ).join('   ');
      row.appendChild(make('td', null, text));
      const cell = make('td');
      cell.appendChild(flagFor(mechanism.active ? 'good' : 'plain',
        mechanism.active ? 'on' : 'zero'));
      row.appendChild(cell);
      body.appendChild(row);
    }
    table.appendChild(body);
    if (phase.solubility_basis) {
      table.appendChild(Object.assign(make('caption'),
        { textContent: `solubility basis: ${phase.solubility_basis}` }));
    }
    panel.appendChild(table);
  }
  return panel;
}

function constantsPanel(unit) {
  const panel = make('div', 'panel');
  panel.appendChild(heading(
    `Settings in ${state.unit}.py (${unit.constants.length})`,
    'Every constant the unit script defines, with the comment it was '
    + 'written with. The value is what the module holds after the model '
    + 'script has had its way with it; where the model rewrote one, the '
    + 'script\'s own value is shown beside it. Edit a value to queue it '
    + '— your .py files are never touched; the edits are applied after '
    + 'the model imports and before the flowsheet is built.'));
  if (state.registry && !state.registry.proved) {
    panel.appendChild(make('p', 'note warn', state.registry.proof_note));
  }

  const entries = new Map();
  for (const item of (state.registry?.units?.[state.unit]) || []) {
    entries.set(item.key, item);
  }

  /* Groups in the order someone tunes them, not alphabetically: the
   * feeds and the kinetics are what a study changes; the plot colours
   * are never. Within a group the editable rows come first. */
  const ORDER = ['Feeds', 'Temperatures', 'Kinetics', 'Solubility',
    'Filter', 'Crystal grid', 'Jacket', 'Vessel', 'Run', 'Other'];
  const groups = new Map();
  for (const row of unit.constants) {
    if (row.structural && !state.showAll) continue;
    if (!groups.has(row.group)) groups.set(row.group, []);
    groups.get(row.group).push(row);
  }
  const ordered = [...groups.entries()].sort(
    (a, b) => (ORDER.indexOf(a[0]) + 99 * (ORDER.indexOf(a[0]) < 0))
            - (ORDER.indexOf(b[0]) + 99 * (ORDER.indexOf(b[0]) < 0)));
  for (const [, rows] of ordered) {
    rows.sort((a, b) => {
      const ea = entries.get(a.key)?.editable ? 0 : 1;
      const eb = entries.get(b.key)?.editable ? 0 : 1;
      return ea - eb || a.name.localeCompare(b.name);
    });
  }
  const hidden = unit.constants.filter(row => row.structural).length;
  if (hidden) {
    const toggle = make('button', 'ghost small',
      state.showAll
        ? `hide the ${hidden} structural constants`
        : `show ${hidden} structural constants (species, paths, colours)`);
    toggle.addEventListener('click', () => {
      state.showAll = !state.showAll;
      render();
    });
    panel.appendChild(toggle);
  }

  const wrap = make('div', 'scroll');
  const table = make('table', 'settings');
  const group = document.createElement('colgroup');
  for (const cls of ['c-name', 'c-model', 'c-comment']) {
    const col = document.createElement('col');
    col.className = cls;
    group.appendChild(col);
  }
  table.appendChild(group);
  /* One value column, not two.
   *
   * It used to print the unit script's value beside an input holding
   * the same number: across the eight units that is 302 of 319 rows
   * saying one thing twice. The 17 that differ are the ones worth
   * seeing -- D01H and D02H have growth and primary nucleation switched
   * off, D03R both for D and E, and every size grid is coarsened -- so
   * the script's value now appears only on those, under the value that
   * replaced it. */
  table.appendChild(headerRow(['setting', 'this model uses', 'comment']));
  const body = make('tbody');
  for (const [group, rows] of ordered) {
    const header = make('tr', 'group');
    const cell = make('th', null, group);
    cell.colSpan = 3;
    header.appendChild(cell);
    body.appendChild(header);
    for (const row of rows) {
      body.appendChild(constantRow(row, entries.get(row.key)));
    }
  }
  table.appendChild(body);
  wrap.appendChild(table);
  panel.appendChild(wrap);
  return panel;
}

/* How each proof outcome reads in the table. The wording matters more than
 * the colour: "unproven" has to be distinguishable from "does nothing", or
 * the badge is worse than no badge. */
const PROOF = {
  build: ['good', 'reaches the solver',
    'perturbing this changed the built flowsheet'],
  'solve-time': ['good', 'read while solving',
    'a law handed to the solver reads this on every call'],
  'captured-by-law': ['good', 'read into a law',
    'the value is fixed when the flowsheet is built, after your edit'],
  unproven: ['warn', 'unproven',
    'a builder reads this but the build did not change; the edit is '
    + 'allowed and not proven'],
  unprovable: ['warn', 'nothing to perturb',
    'this is empty in the script, so there is no way to prove it either way'],
  alias: ['bad', 'alias', 'edit the constant it is copied from'],
  absent: ['plain', 'not in this model', ''],
  unread: ['plain', 'not read', 'nothing reads this outside its reports'],
  'no-population-balance': ['plain', 'no population balance', ''],
  error: ['bad', 'the build fails', ''],
};

function constantRow(row, item) {
  const tr = make('tr');
  const name = make('th', null, row.name);
  if (row.structural) {
    name.title = 'structural: shapes the model, not a number to tune';
    name.classList.add('zero');
  }
  tr.appendChild(name);

  const model = make('td', 'value-cell');
  const edited = Object.prototype.hasOwnProperty.call(state.overrides,
    row.key);
  if (item && item.editable && !state.offline) {
    model.appendChild(valueInput(row, item));
  } else {
    model.appendChild(make('span', null, row.contested ? row.display : ''));
  }
  if (row.contested) {
    model.appendChild(badge('warn', 'model sets this'));
    // The replaced value, on the 5 % of rows where there is one.
    const was = make('span', 'annot was',
      `${row.key.split('.')[0]}.py says ${row.script_value}`);
    model.appendChild(was);
  }
  const proof = item?.proof?.how || (item?.editable ? null : 'unread');
  if (proof && PROOF[proof]) {
    const [kind, label, why] = PROOF[proof];
    const flag = badge(kind, label);
    /* The full reason is the tooltip. It runs to a sentence or three, and
     * in the cell it pushed every row to four lines deep and buried the
     * numbers the table is for. */
    flag.title = item?.proof?.note || item?.reason || why;
    model.appendChild(flag);
  }
  if (edited) tr.classList.add('edited');
  tr.appendChild(model);

  const comment = make('td', 'comment', row.comment);
  if (item?.units) {
    comment.appendChild(make('span', 'sub', ` [${item.units}]`));
  }
  if (item?.sensitive) {
    const warn = flagFor('warn', 'assumption');
    warn.title = item.sensitive;
    comment.appendChild(warn);
  }
  tr.appendChild(comment);
  return tr;
}

/* One editable cell. Numbers are a number input; a tuple, a grid and a
 * per-species mapping are text, because their shape is the thing being
 * edited and a row of spinners hides it. The placeholder says the shape. */
function valueInput(row, item) {
  const wrap = make('span', 'edit');
  const input = make('input');
  input.type = item.kind === 'number' ? 'number' : 'text';
  if (item.kind === 'number') input.step = 'any';
  input.value = textFor(row, item);
  input.size = Math.min(Math.max(String(input.value).length + 2, 8), 34);
  /* What the run was solved with. The edit is cleared by typing this back
   * in, or by emptying the cell -- compared against the original, never
   * against the pending edit, or focusing an edited cell and leaving it
   * would drop the edit without saying so. */
  const original = textFor(row, item, true);
  input.title = shapeHint(item);
  input.dataset.key = row.key;
  if (Object.prototype.hasOwnProperty.call(state.overrides, row.key)) {
    input.classList.add('edited');
  }
  input.addEventListener('change', () => {
    const text = input.value.trim();
    if (text === '' || text === original) {
      delete state.overrides[row.key];
      input.classList.remove('edited');
    } else {
      try {
        state.overrides[row.key] = parseValue(text, item);
        input.classList.add('edited');
        input.classList.remove('bad');
      } catch (error) {
        input.classList.add('bad');
        input.title = error.message;
        return;
      }
    }
    validateEdits();
    paintEdits();
  });
  wrap.appendChild(input);
  return wrap;
}

function textFor(row, item, originalOnly) {
  const value = (!originalOnly
    && Object.prototype.hasOwnProperty.call(state.overrides, row.key))
    ? state.overrides[row.key] : row.value;
  if (item.kind === 'grid' && value && typeof value === 'object'
      && !Array.isArray(value)) {
    return `${value.start}, ${value.stop}, ${value.step}`;
  }
  if (Array.isArray(value)) return value.join(', ');
  if (value && typeof value === 'object') return JSON.stringify(value);
  return String(value);
}

function shapeHint(item) {
  if (item.parts) return `${item.parts.join(', ')}`
    + (item.units ? ` [${item.units}]` : '');
  if (item.kind === 'mapping') return 'JSON, one entry per species';
  if (item.kind === 'tuple' || item.kind === 'array') {
    return 'numbers separated by commas';
  }
  const range = [item.low, item.high].some(v => v !== null && v !== undefined)
    ? ` (${item.low ?? '-inf'} to ${item.high ?? 'inf'})` : '';
  return (item.units || 'a number') + range;
}

function parseValue(text, item) {
  if (item.kind === 'mapping') {
    try {
      return JSON.parse(text);
    } catch (error) {
      throw new Error('this one wants JSON, e.g. {"D": [10, 0, 1]}');
    }
  }
  if (item.kind === 'bool') return text === 'true' || text === '1';
  const numbers = text.split(',').map(part => {
    const value = Number(part.trim());
    if (part.trim() === '' || Number.isNaN(value)) {
      throw new Error(`"${part.trim()}" is not a number`);
    }
    return value;
  });
  if (item.kind === 'number') {
    if (numbers.length !== 1) throw new Error('this one wants one number');
    return numbers[0];
  }
  return numbers;
}

function settingsPanel(unit) {
  /* Two tables, and they are not the same table.
   *
   * The first is read off the vessel the solver was handed, so every
   * unit of every model has one. The second is the unit script's own
   * settings_rows() -- the engineer's summary in the engineer's words,
   * and the better table where it can be called. Most of them cannot be
   * called from here: they want the profiles and balance of a
   * standalone run, and those read the finite-volume crystal
   * distribution, which the moments model does not have and the lite
   * model never built. */
  const panel = make('div', 'panel');
  panel.appendChild(heading(`How ${state.unit} was built`,
    'Read off the vessel the flowsheet handed the solver: its geometry, '
    + 'what each phase was charged with at t = 0, and every stream into '
    + 'it with where that stream comes from. Outlets are not here '
    + 'because at build time an outlet is a copy of the vessel\'s own '
    + 'phase — what it discharges is on the Streams tab, after the '
    + 'solve.'));
  panel.appendChild(groupedTable(unit.built_rows || []));

  const script = unit.settings || [];
  if (script.length) {
    panel.appendChild(heading(`${state.unit}.settings_rows()`,
      'The unit script\'s own summary table, called on this run\'s '
      + 'vessel. Where a script has one that can be called from here, '
      + 'it is the better table: it says what its author thought was '
      + 'worth saying.', 'h3'));
    panel.appendChild(groupedTable(script));
  } else if (unit.settings_note) {
    const note = make('p', 'note');
    note.appendChild(flagFor('plain', 'script table unavailable'));
    note.appendChild(document.createTextNode(` ${unit.settings_note}`));
    panel.appendChild(note);
  }
  return panel;
}

function groupedTable(rows) {
  /* One table, grouped by the rows' own group column -- the group
   * becomes a spanning header rather than repeating down the left, so
   * the eye reads settings and not the word "Geometry" four times. */
  const table = make('table', 'prose');
  table.appendChild(headerRow(['setting', 'value']));
  const body = make('tbody');
  let current = null;
  for (const row of rows) {
    if (row.group !== current) {
      current = row.group;
      const head = make('tr', 'group');
      const cell = make('th', null, current);
      cell.colSpan = 2;
      head.appendChild(cell);
      body.appendChild(head);
    }
    const tr = make('tr');
    tr.appendChild(make('th', null, row.setting));
    tr.appendChild(make('td', null, row.value));
    body.appendChild(tr);
  }
  table.appendChild(body);
  return table;
}

/* ----------------------------------------------------------- 3 streams */
function renderStreams() {
  const host = $('#panel-streams');
  host.textContent = '';
  if (state.diff && !state.diff.error) {
    host.appendChild(verdictPanel());
    host.appendChild(diffTable());
    const units = unitsDiffPanel();
    if (units) host.appendChild(units);
  } else if (state.diff?.error) {
    host.appendChild(make('p', 'note bad-text',
      `could not compare: ${state.diff.error}`));
  }
  const payload = state.data.streams;
  if (!payload) {
    host.appendChild(make('p', 'empty', 'this run exported no stream table'));
    return;
  }

  const controls = make('div', 'row');
  const toggle = make('button', null,
    state.grams ? 'Showing g/s — switch to kg/s' : 'Showing kg/s — switch to g/s');
  toggle.addEventListener('click', () => { state.grams = !state.grams; render(); });
  controls.appendChild(toggle);
  const csv = make('button', null, 'Download CSV');
  csv.addEventListener('click', () => download(
    `${state.runId}-streams.csv`, streamsCsv(payload)));
  controls.appendChild(csv);
  controls.appendChild(make('span', 'note',
    `${Object.keys(payload.streams).length} streams, `
    + `${payload.species.length} species, in process order`));
  host.appendChild(controls);

  const wrap = make('div', 'scroll');
  const table = make('table');
  table.appendChild(headerRow(['stream', 'T [K]', `total [${flowUnit()}]`,
    'crystals', 'L/s', 'holdup L', ...payload.species]));
  const body = make('tbody');
  for (const label of payload.order) {
    const row = payload.streams[label];
    const tr = make('tr');
    tr.appendChild(make('th', null, label));
    tr.appendChild(numeric(row.temp));
    tr.appendChild(numeric(row.total * scale()));
    tr.appendChild(numeric(row.crystals * scale()));
    tr.appendChild(numeric(row.volume_Ls === null ? null : row.volume_Ls * 1e3));
    tr.appendChild(numeric(row.holdup_L));
    for (const species of payload.species) {
      const dissolved = row.liquid[species] || 0;
      const solid = row.solid[species] || 0;
      const cell = numeric((dissolved + solid) * scale());
      if (solid > 0) {
        cell.title = `dissolved ${flow(dissolved)} + crystals `
          + `${flow(solid)} ${flowUnit()}`;
        cell.style.fontWeight = '600';
      }
      tr.appendChild(cell);
    }
    body.appendChild(tr);
  }
  table.appendChild(body);
  table.appendChild(Object.assign(make('caption'), {
    textContent: 'A bold cell carries crystals as well as dissolved mass; '
      + 'hover it for the split. L/s is at the steady-state density '
      + '(stream_volume.py).',
  }));
  wrap.appendChild(table);
  host.appendChild(wrap);
  host.appendChild(balancePanel());
}

function streamsCsv(payload) {
  const header = ['stream', 'T_K', 'total_kg_s', 'crystals_kg_s', 'volume_L_s',
    'holdup_L', ...payload.species.map(s => `${s}_dissolved_kg_s`),
    ...payload.species.map(s => `${s}_solid_kg_s`)].join(',');
  const rows = payload.order.map(label => {
    const row = payload.streams[label];
    return [label, row.temp, row.total, row.crystals,
      row.volume_Ls === null ? '' : row.volume_Ls * 1e3, row.holdup_L ?? '',
      ...payload.species.map(s => row.liquid[s] ?? 0),
      ...payload.species.map(s => row.solid[s] ?? 0)].join(',');
  });
  return [header, ...rows].join('\n');
}

function unitsCsv(units) {
  const head = ['unit', 'kind', 'name', 'value', 'group', 'reaches the '
    + 'solver', 'how it was proved', 'note'];
  const lines = [head.map(csvCell).join(',')];
  /* The registry is keyed by unit, each a list, so flatten it once
   * rather than scanning it per constant. */
  const proof = {};
  for (const rows of Object.values(state.registry?.units || {})) {
    for (const row of rows) proof[row.key] = row;
  }

  for (const [name, unit] of Object.entries(units)) {
    for (const row of unit.built_rows || []) {
      lines.push([name, 'how it was built', row.setting, row.value,
        row.group || '', '', '', ''].map(csvCell).join(','));
    }
    for (const row of unit.settings || []) {
      lines.push([name, 'the script\u2019s own table', row.setting,
        row.value, row.group || '', '', '', ''].map(csvCell).join(','));
    }
    for (const row of unit.constants || []) {
      const item = proof[row.key] || {};
      const how = item.proof?.how || '';
      lines.push([name, 'script constant', row.key,
        row.display ?? row.value, row.group || '',
        item.proof ? (item.proof.reaches ? 'yes' : 'no') : '',
        how, item.proof?.note || row.comment || ''
      ].map(csvCell).join(','));
    }
  }
  return lines.join('\n');
}

function assumptionsCsv(payload) {
  const head = ['kind', 'what', 'detail', 'unit script says',
    'this model uses'];
  const lines = [head.map(csvCell).join(',')];
  const written = payload.written || {};
  const put = (...cells) => lines.push(cells.map(csvCell).join(','));

  for (const item of written.shared || []) {
    put('written down, every model', item, '', '', '');
  }
  for (const item of written.changes || []) {
    put(`written down, ${written.model || 'this model'}`, item, '', '', '');
  }
  for (const [name, unit] of Object.entries(written.units || {})) {
    for (const line of unit.lines || []) {
      put('written down, per unit', name, line, '', '');
    }
  }
  for (const item of payload.derived || []) {
    put('read from this run', item.title || '', item.detail || '', '', '');
    for (const row of item.items || []) {
      put('read from this run', row.key, '', row.script, row.model);
    }
  }
  for (const item of payload.argued_with || []) {
    put(`an edit argues with it (${item.severity || ''})`, item.key || '',
      item.message || '', '', '');
  }
  return lines.join('\n');
}

function csvCell(value) {
  /* A comma or a quote in a stated assumption is normal prose, and
   * without this it silently becomes two columns in Excel. */
  const text = value === null || value === undefined ? '' : String(value);
  return /[",\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}

function download(name, text) {
  const blob = new Blob([text], { type: 'text/csv' });
  const link = Object.assign(document.createElement('a'),
    { href: URL.createObjectURL(blob), download: name });
  link.click();
  URL.revokeObjectURL(link.href);
}

/* ------------------------------------------------------------- 4 plots */
function renderPlots() {
  const host = $('#panel-plots');
  host.textContent = '';
  const series = state.data.series;
  if (!series || !Object.keys(series.units || {}).length) {
    host.appendChild(make('p', 'empty',
      'this run has no time series (it was imported from saved results, '
      + 'which hold the final time only)'));
    return;
  }

  const controls = make('div', 'row');
  const logToggle = make('button', null,
    state.logY ? 'Log y: on' : 'Log y: off');
  logToggle.setAttribute('aria-pressed', String(state.logY));
  logToggle.addEventListener('click', () => { state.logY = !state.logY; render(); });
  logToggle.title = 'A log y axis, floored at the smallest positive value '
    + 'on each plot. A startup profile begins at exactly zero, so the '
    + 'zeros sit on the floor rather than removing the axis.';
  controls.appendChild(logToggle);
  // After the charts are drawn, say whether any of them could take it.
  // A plot whose every value is zero has no log axis to give, and a
  // button that silently does nothing looks broken.
  const logNote = make('span', 'note');
  controls.appendChild(logNote);
  requestAnimationFrame(() => {
    const figures = [...document.querySelectorAll('#panel-plots figure')];
    const able = figures.filter(f => f.dataset.logAvailable === 'true');
    if (state.logY && figures.length && !able.length) {
      logNote.textContent = 'nothing on these plots is positive, '
        + 'so there is no log axis to draw';
    } else if (state.logY && able.length < figures.length) {
      logNote.textContent = `log on ${able.length} of ${figures.length} `
        + 'panels; the rest are all zero';
    } else {
      logNote.textContent = '';
    }
  });
  const tableToggle = make('button', null,
    state.tableView ? 'Table view: on' : 'Table view: off');
  tableToggle.setAttribute('aria-pressed', String(state.tableView));
  tableToggle.addEventListener('click', () => {
    state.tableView = !state.tableView; render();
  });
  controls.appendChild(tableToggle);
  controls.appendChild(make('span', 'note',
    `time in hours on x, ${flowUnit()} on y`));
  host.appendChild(controls);

  host.appendChild(settlingPanel(series));
  host.appendChild(heading('Crystals discharged, per unit',
    'One panel per unit. The four product species keep the colours the '
    + 'flowsheet scripts fix for them, so a species is the same colour in '
    + 'every panel; each line is also named at its right-hand end.', 'h3'));
  host.appendChild(crystalCharts(series));

  host.appendChild(heading('Temperature',
    'All eight vessels on one axis, each line named at its end.', 'h3'));
  host.appendChild(temperatureChart(series));

  host.appendChild(heading('Dissolved species, per unit',
    'Small multiples, one panel per species: the solvents and intermediates '
    + 'differ by four orders of magnitude, so one shared y axis would hide '
    + 'all but the largest. A single series needs no colour of its own.',
    'h3'));
  host.appendChild(dissolvedCharts(series));
}

function settlingPanel(series) {
  const panel = make('div', 'panel');
  panel.appendChild(heading('Change over the last 10 % of the run',
    'The scripts\' own settling measure: the largest relative move in a '
    + 'discharge over the final tenth. Below about 1 % the run has '
    + 'settled, and the stream table can be read as a steady state.'));
  const table = make('table');
  table.appendChild(headerRow(['unit', 'change', '']));
  const body = make('tbody');
  for (const [unit, value] of Object.entries(series.settling || {})) {
    const row = make('tr');
    row.appendChild(make('th', null, unit));
    row.appendChild(numeric(value * 100, '%'));
    const cell = make('td');
    cell.appendChild(flagFor(value < 0.01 ? 'good' : value < 0.05 ? 'warn' : 'bad',
      value < 0.01 ? 'settled' : value < 0.05 ? 'nearly' : 'still moving'));
    row.appendChild(cell);
    body.appendChild(row);
  }
  table.appendChild(body);
  panel.appendChild(table);
  return panel;
}

function figureFor(title, subtitle) {
  const figure = make('figure');
  const caption = make('figcaption', null, title);
  if (subtitle) caption.appendChild(make('span', ' sub', ` — ${subtitle}`));
  figure.appendChild(caption);
  figure.appendChild(make('div', 'chart-body'));
  return figure;
}

function toSeries(record, kind, names) {
  const hours = record.time_s.map(t => t / 3600);
  return names.map(name => ({
    name,
    colour: SPECIES_COLOUR[name],
    points: hours.map((h, i) => [h, (record[kind][name] || [])[i] * scale()]),
  }));
}

function crystalCharts(series) {
  const grid = make('div', 'charts');
  for (const unit of UNIT_ORDER) {
    const record = series.units[unit];
    if (!record) continue;
    const names = Object.keys(record.crystals);
    if (!names.length) continue;
    const data = toSeries(record, 'crystals', names);
    const figure = figureFor(unit, `crystals out [${flowUnit()}]`);
    grid.appendChild(figure);
    drawInto(figure, data, `crystal flow [${flowUnit()}]`);
  }
  if (!grid.children.length) {
    grid.appendChild(make('p', 'empty', 'no crystal flows in this run'));
  }
  return grid;
}

function temperatureChart(series) {
  const grid = make('div', 'charts');
  const data = UNIT_ORDER
    .filter(unit => (series.units[unit]?.temp || []).length)
    .map(unit => ({
      name: unit,
      colour: unitColour(unit),
      points: series.units[unit].time_s.map((t, i) =>
        [t / 3600, series.units[unit].temp[i]]),
    }));
  if (!data.length) {
    grid.appendChild(make('p', 'empty',
      'this model did not record vessel temperatures'));
    return grid;
  }
  const figure = figureFor('Vessel temperature', 'K');
  grid.appendChild(figure);
  drawInto(figure, data, 'temperature [K]', { height: 240, logY: false });
  return grid;
}

function dissolvedCharts(series) {
  const record = series.units[state.unit] || series.units[UNIT_ORDER[0]];
  const picker = make('div', 'unit-tabs');
  for (const unit of UNIT_ORDER) {
    if (!series.units[unit]) continue;
    const button = make('button', null, unit);
    button.setAttribute('aria-pressed', String(unit === state.unit));
    button.addEventListener('click', () => { state.unit = unit; render(); });
    picker.appendChild(button);
  }
  const holder = make('div');
  holder.appendChild(picker);
  const grid = make('div', 'charts small');
  for (const [name, values] of Object.entries(record.dissolved)) {
    const figure = figureFor(`${state.unit} · ${name}`, flowUnit());
    grid.appendChild(figure);
    drawInto(figure, [{
      name,
      colour: SPECIES_COLOUR[name] || 'var(--ink-series)',
      points: record.time_s.map((t, i) => [t / 3600, values[i] * scale()]),
    }], `${name} [${flowUnit()}]`, { height: 150 });
  }
  holder.appendChild(grid);
  return holder;
}

function drawInto(figure, data, yLabel, extra = {}) {
  const options = {
    series: data, xLabel: 'time [h]', yLabel,
    logY: state.logY, title: yLabel, ...extra,
  };
  queueMicrotask(() => {
    lineChart(figure, options);
    if (state.tableView) {
      const wrap = make('div', 'scroll');
      wrap.style.maxHeight = '220px';
      wrap.appendChild(seriesTable(data, 'time [h]'));
      figure.querySelector('.chart-body').appendChild(wrap);
    }
    const csv = make('button', null, 'CSV');
    csv.style.marginTop = '6px';
    csv.addEventListener('click', () => download(
      `${state.runId}-${yLabel.replace(/\W+/g, '_')}.csv`,
      seriesCsv(data, 'time_h')));
    figure.appendChild(csv);
  });
}

/* ------------------------------------------------------- 5 assumptions */
function renderAssumptions() {
  const host = $('#panel-assumptions');
  host.textContent = '';
  const payload = state.data.assumptions;
  if (!payload) {
    host.appendChild(make('p', 'empty', 'this run exported no assumptions'));
    return;
  }
  const written = payload.written || {};

  const head = make('div', 'panel');
  head.appendChild(make('h2', null, written.title || state.data.run.model));
  head.appendChild(make('p', 'note', written.summary || ''));
  const kv = make('dl', 'kv');
  const provenance = state.data.run.provenance || {};
  for (const [key, value] of [
    ['Script', written.source || ''],
    ['Recycle streams', written.recycle ? 'yes' : 'no'],
    ['Repository commit', (provenance.git_commit || '').slice(0, 12) || 'unknown'],
    ['PharmaPy', provenance.pharmapy || 'unknown'],
    ['Solved', provenance.started || ''],
  ]) {
    kv.appendChild(make('dt', null, key));
    kv.appendChild(make('dd', null, value));
  }
  head.appendChild(kv);
  head.appendChild(make('p', 'note',
    'The written assumptions below are typed into flowsheet_profiles.py from '
    + 'the script docstrings, so they are quoted with the script and commit '
    + 'they belong to rather than presented as derived facts.'));
  host.appendChild(head);

  if ((payload.argued_with || []).length) {
    const panel = make('div', 'panel');
    panel.appendChild(make('h2', null, 'Your edits argue with these'));
    const list = make('ul', 'assumptions');
    for (const item of payload.argued_with) {
      const entry = make('li');
      entry.appendChild(flagFor(
        item.severity === 'overridden' ? 'warn' : 'bad', item.severity));
      entry.appendChild(document.createTextNode(` ${item.key}: ${item.message}`));
      list.appendChild(entry);
    }
    panel.appendChild(list);
    host.appendChild(panel);
  }

  const derivedPanel = make('div', 'panel');
  derivedPanel.appendChild(heading('Derived from this run',
    'Found by comparing the unit scripts\' constants before and after '
    + 'the model script imported -- not a list kept by hand, so it '
    + 'cannot go stale.'));
  if (!(payload.derived || []).length) {
    derivedPanel.appendChild(make('p', 'note',
      'This model rewrote nothing in the unit scripts.'));
  }
  for (const item of payload.derived || []) {
    derivedPanel.appendChild(make('h3', null, item.title));
    derivedPanel.appendChild(make('p', 'note', item.detail));
    if (item.items.length) {
      const table = make('table', 'prose');
      table.appendChild(headerRow(['constant', 'unit script says',
        'this model uses']));
      const body = make('tbody');
      for (const row of item.items) {
        const tr = make('tr');
        tr.appendChild(make('th', null, row.key));
        tr.appendChild(make('td', null, row.script));
        tr.appendChild(make('td', null, row.model));
        body.appendChild(tr);
      }
      table.appendChild(body);
      derivedPanel.appendChild(table);
    }
  }
  host.appendChild(derivedPanel);

  const csv = make('button', 'ghost',
    'Download every assumption as CSV');
  csv.addEventListener('click', () => download(
    `${state.runId}-assumptions.csv`, assumptionsCsv(payload)));
  derivedPanel.appendChild(csv);

  const writtenPanel = make('div', 'panel');
  writtenPanel.appendChild(make('h2', null,
    'Written down, shared by every model'));
  writtenPanel.appendChild(listOf(written.shared || []));
  writtenPanel.appendChild(make('h2', null, 'Written down, this model'));
  writtenPanel.appendChild(listOf(written.changes || []));
  host.appendChild(writtenPanel);

  const unitsPanel = make('div', 'panel');
  const entries = Object.entries(written.units || {});
  // A column that says the same word eight times is not a column. On
  // lite and lite_recycle every vessel carries one lumped solid mass,
  // so the kind belongs in the heading; on full it splits into
  // population balance and the one pass-through, and on med into four
  // kinds, and then the column earns its place.
  const kinds = new Set(entries.map(([, e]) => e.kind_label));
  const uniform = kinds.size === 1 ? [...kinds][0] : null;
  unitsPanel.appendChild(heading(
    uniform
      ? `What each unit's solids do \u2014 all ${uniform}`
      : "What each unit's solids do",
    uniform
      ? `Every vessel in this model treats its solids the same way, as `
        + `${uniform}, so there is no column for it. Other models do `
        + `differ: full is a population balance everywhere except D02R, `
        + `which passes solids through, and med mixes four kinds.`
      : 'How each vessel represents its solids. Where they differ, the '
        + 'difference is the model: a population balance resolves a '
        + 'crystal size distribution, moments carry only mu0 to mu3, '
        + 'and a lumped mass answers how much and not what size.'));
  const table = make('table', 'prose');
  table.appendChild(headerRow(
    uniform ? ['unit', 'notes'] : ['unit', 'solids model', 'notes']));
  const body = make('tbody');
  for (const [unit, entry] of entries) {
    const row = make('tr');
    row.appendChild(make('th', null, unit));
    if (!uniform) row.appendChild(make('td', null, entry.kind_label));
    row.appendChild(make('td', null, entry.lines.join('; ')));
    body.appendChild(row);
  }
  table.appendChild(body);
  unitsPanel.appendChild(table);
  host.appendChild(unitsPanel);
}

function listOf(items) {
  const list = make('ul', 'assumptions');
  for (const text of items) list.appendChild(make('li', null, text));
  return list;
}

/* ------------------------------------------------------------ 6 solver */
/* ------------------------------------------------------ two runs */
/* A run answers "what does the plant do". Two answer "what does this
 * parameter do", which is the question a study is asking, and it is not
 * one you can answer by reading two stream tables in turn: the numbers
 * that matter move in the fourth figure. Picking a baseline turns every
 * number on the Streams tab into a pair and a difference. */

async function setBaseline(id) {
  state.baseline = id || null;
  state.diff = null;
  if (state.baseline && state.runId) {
    try {
      state.diff = await getJSON(
        `/api/compare/${encodeURIComponent(state.baseline)}`
        + `/${encodeURIComponent(state.runId)}`);
    } catch (error) {
      state.diff = { error: error.message };
    }
  }
  render();
}

function fillBaselinePicker() {
  const picker = $('#baseline-picker');
  if (!picker) return;
  picker.textContent = '';
  const none = make('option', null, 'nothing');
  none.value = '';
  picker.appendChild(none);
  for (const run of state.runs) {
    if (run.id === state.runId) continue;
    const option = make('option', null, runLabel(run));
    option.value = run.id;
    if (run.id === state.baseline) option.selected = true;
    picker.appendChild(option);
  }
}

function verdictPanel() {
  const diff = state.diff;
  const panel = make('div', 'panel');
  panel.appendChild(make('h2', null,
    `Against ${diff.before.id}`));

  if (diff.verdict.state !== 'ok') {
    const note = make('p', 'note');
    note.appendChild(flagFor(
      diff.verdict.state === 'no-effect' ? 'warn' : 'bad',
      diff.verdict.state));
    note.appendChild(make('span', null, ` ${diff.verdict.message}`));
    panel.appendChild(note);
  }
  if (diff.settling) {
    const note = make('p', 'note');
    note.appendChild(flagFor('warn', 'not settled'));
    note.appendChild(make('span', null, ` ${diff.settling.message}`));
    panel.appendChild(note);
  }

  if (!diff.config.length) {
    panel.appendChild(make('p', 'note',
      'Nothing in the configuration differs.'));
  } else {
    const table = make('table');
    table.appendChild(headerRow(['what', 'baseline', 'this run', '']));
    const body = make('tbody');
    for (const item of diff.config) {
      const row = make('tr');
      row.appendChild(make('th', null, item.what));
      row.appendChild(make('td', null, JSON.stringify(item.before)));
      row.appendChild(make('td', null, JSON.stringify(item.after)));
      const cell = make('td');
      cell.appendChild(flagFor(item.kind === 'override' ? 'good' : 'plain',
        item.kind));
      row.appendChild(cell);
      body.appendChild(row);
    }
    table.appendChild(body);
    panel.appendChild(table);
  }
  return panel;
}

function diffTable() {
  const diff = state.diff;
  const panel = make('div', 'panel');
  const moved = diff.streams.rows.filter(row => row.moved).length;
  panel.appendChild(heading(
    `What changed in the streams (${moved} of `
    + `${diff.streams.rows.length} moved)`,
    'Both differences, because neither alone is honest: a 300 % change '
    + 'in a flow of 1e-9 kg/s is noise, and a 0.04 % change in the main '
    + 'product is not. Sorted by the size of the absolute move; rows '
    + 'that did not move at all are at the bottom. Hover a species cell '
    + 'for its pair.'));

  const wrap = make('div', 'scroll');
  const table = make('table');
  table.appendChild(headerRow(['stream', `total ${flowUnit()}`, 'change',
    'relative', 'crystals', 'change', 'T [K]', 'biggest species move']));
  const body = make('tbody');
  for (const row of diff.streams.rows) {
    if (row.missing) {
      const tr = make('tr');
      tr.appendChild(make('th', null, row.stream));
      const cell = make('td', null,
        `only in the ${row.missing === 'before' ? 'this run' : 'baseline'}`);
      cell.colSpan = 7;
      tr.appendChild(cell);
      body.appendChild(tr);
      continue;
    }
    const tr = make('tr');
    if (!row.moved) tr.classList.add('zero');
    tr.appendChild(make('th', null, row.stream));
    tr.appendChild(numeric(row.total.after * scale()));
    tr.appendChild(deltaCell(row.total));
    tr.appendChild(relativeCell(row.total));
    tr.appendChild(numeric(row.crystals.after * scale()));
    tr.appendChild(deltaCell(row.crystals));
    tr.appendChild(numeric(row.temp.after));

    const species = Object.entries(row.species)
      .filter(([, pair]) => pair.moved)
      .sort((a, b) => Math.abs(b[1].delta) - Math.abs(a[1].delta));
    const cell = make('td');
    if (species.length) {
      const [name, pair] = species[0];
      const tag = make('span', null, `${name} `);
      tag.style.color = SPECIES_COLOUR[name] || 'inherit';
      cell.appendChild(tag);
      cell.appendChild(make('span', null, signed(pair.delta * scale())));
      if (pair.relative !== null) {
        cell.appendChild(make('span', 'sub',
          ` (${signed(pair.relative * 100, 2)} %)`));
      }
      cell.title = species.map(([s, p]) =>
        `${s}: ${formatValue(p.before * scale(), 4)} -> `
        + `${formatValue(p.after * scale(), 4)}`).join('\n');
    }
    tr.appendChild(cell);
    body.appendChild(tr);
  }
  table.appendChild(body);
  wrap.appendChild(table);
  panel.appendChild(wrap);

  const button = make('button', 'ghost', 'Download the comparison as CSV');
  button.addEventListener('click', () => download(
    `compare-${diff.before.id}-${diff.after.id}.csv`, diffCsv()));
  panel.appendChild(button);
  return panel;
}

function deltaCell(pair) {
  const cell = numeric(pair.delta * scale());
  if (pair.moved) cell.classList.add(pair.delta > 0 ? 'up' : 'down');
  return cell;
}

function relativeCell(pair) {
  if (pair.relative === null) return make('td', 'num', '--');
  const cell = make('td', 'num', `${signed(pair.relative * 100, 3)} %`);
  if (pair.moved) cell.classList.add(pair.relative > 0 ? 'up' : 'down');
  return cell;
}

function signed(value, digits = 4) {
  const text = formatValue(Math.abs(value), digits);
  return (value > 0 ? '+' : value < 0 ? '\u2212' : '') + text;
}

function diffCsv() {
  const diff = state.diff;
  const head = ['stream', 'quantity', 'baseline', 'this run', 'change',
    'relative'];
  const lines = [head.join(',')];
  const unit = flowUnit();
  for (const row of diff.streams.rows) {
    if (row.missing) continue;
    const put = (what, pair) => lines.push([row.stream, what,
      pair.before * scale(), pair.after * scale(), pair.delta * scale(),
      pair.relative === null ? '' : pair.relative].join(','));
    put(`total [${unit}]`, row.total);
    put(`crystals [${unit}]`, row.crystals);
    for (const [name, pair] of Object.entries(row.species)) {
      put(`${name} [${unit}]`, pair);
    }
    lines.push([row.stream, 'temperature [K]', row.temp.before,
      row.temp.after, row.temp.delta, ''].join(','));
  }
  return lines.join('\n');
}

function unitsDiffPanel() {
  const rows = state.diff.units;
  if (!rows.length) return null;
  const panel = make('div', 'panel');
  panel.appendChild(heading(
    `${rows.length} constant${rows.length === 1 ? '' : 's'} differ `
    + 'between the two builds',
    'Not the same list as the overrides: this also catches a constant '
    + 'one model rewrote on import and the other did not, which is the '
    + 'real difference when the two runs are of different models.'));
  const table = make('table', 'prose');
  table.appendChild(headerRow(['constant', 'baseline', 'this run']));
  const body = make('tbody');
  for (const row of rows.slice(0, 200)) {
    const tr = make('tr');
    tr.appendChild(make('th', null, row.key));
    tr.appendChild(make('td', null, String(row.before ?? '--')));
    tr.appendChild(make('td', null, String(row.after ?? '--')));
    body.appendChild(tr);
  }
  table.appendChild(body);
  panel.appendChild(table);
  return panel;
}

/* ------------------------------------------------------ pending edits */
/* The edits live outside any one tab: you change a value in Unit ops and
 * start the solve from the same bar, without hunting for the Solver tab.
 * Nothing is applied until that button is pressed -- the bar is a queue,
 * and the run it starts is a new run, never a mutation of this one. */

function editsBar() {
  const keys = Object.keys(state.overrides);
  const bar = make('div', 'edits-bar');
  bar.id = 'edits-bar';
  if (!keys.length) {
    bar.hidden = true;
    return bar;
  }
  const head = make('div', 'edits-head');
  head.appendChild(make('b', null,
    `${keys.length} edit${keys.length === 1 ? '' : 's'} queued`));
  const checked = state.checked;
  if (checked && checked.problems.length) {
    head.appendChild(flagFor('bad',
      `${checked.problems.length} will not be accepted`));
  } else if (checked) {
    head.appendChild(flagFor('good', 'all accepted'));
  }
  bar.appendChild(head);

  const list = make('ul', 'edits-list');
  for (const key of keys.sort()) {
    const item = make('li');
    item.appendChild(make('code', null, key));
    item.appendChild(make('span', null,
      ` → ${JSON.stringify(state.overrides[key])}`));
    const was = checked?.current?.[key];
    if (was !== undefined) {
      item.appendChild(make('span', 'sub', `  (was ${JSON.stringify(was)})`));
    }
    const drop = make('button', 'ghost small', 'drop');
    drop.addEventListener('click', () => {
      delete state.overrides[key];
      validateEdits();
      render();
    });
    item.appendChild(drop);
    list.appendChild(item);
  }
  bar.appendChild(list);

  for (const problem of checked?.problems || []) {
    bar.appendChild(make('p', 'note bad-text', problem.message));
  }
  for (const item of checked?.unproven || []) {
    const note = make('p', 'note');
    note.appendChild(flagFor('warn', item.how));
    note.appendChild(make('span', null, ` ${item.key}: ${item.note}`));
    bar.appendChild(note);
  }
  for (const item of checked?.argued_with || []) {
    const note = make('p', 'note');
    note.appendChild(flagFor('warn', item.severity));
    note.appendChild(make('span', null, ` ${item.key}: ${item.message}`));
    bar.appendChild(note);
  }

  const actions = make('div', 'controls');
  const go = make('button', 'primary',
    `Solve with ${keys.length === 1 ? 'this edit' : 'these edits'}`);
  go.disabled = Boolean(checked?.problems?.length) || Boolean(state.job?.live);
  go.addEventListener('click', () => {
    if (!state.form) state.form = defaultForm();
    show('solver');
    startRun(false);
  });
  actions.appendChild(go);

  const python = make('button', 'ghost', 'Copy as Python');
  python.addEventListener('click', () => copyPython(python));
  actions.appendChild(python);

  const reset = make('button', 'ghost', 'Drop all');
  reset.addEventListener('click', () => {
    state.overrides = {};
    state.checked = null;
    render();
  });
  actions.appendChild(reset);
  bar.appendChild(actions);
  return bar;
}

function paintEdits() {
  const current = $('#edits-bar');
  if (current) current.replaceWith(editsBar());
}

function validateEdits() {
  clearTimeout(state.checking);
  if (!Object.keys(state.overrides).length) {
    state.checked = null;
    paintEdits();
    return;
  }
  state.checking = setTimeout(async () => {
    try {
      state.checked = await postJSON('/api/validate',
        { run: state.runId, overrides: state.overrides });
    } catch (error) {
      state.checked = { problems: [{ key: '', message: error.message }],
        unproven: [], argued_with: [], current: {} };
    }
    paintEdits();
  }, 250);
}

async function copyPython(button) {
  const original = button.textContent;
  try {
    const answer = await postJSON('/api/python',
      { run: state.runId, overrides: state.overrides });
    await navigator.clipboard.writeText(answer.python);
    button.textContent = 'copied';
  } catch (error) {
    /* no clipboard permission, or the server said no: show it instead, so
     * the snippet is never lost to a permission prompt */
    try {
      const answer = await postJSON('/api/python',
        { run: state.runId, overrides: state.overrides });
      const box = make('pre', 'log', answer.python);
      $('#edits-bar').appendChild(box);
      button.textContent = 'shown below';
    } catch (inner) {
      button.textContent = inner.message;
    }
  }
  setTimeout(() => { button.textContent = original; }, 2500);
}

function offlineNote() {
  const panel = make('div', 'panel');
  panel.appendChild(heading('An exported copy',
    'This file carries one run and nothing behind it, so there is '
    + 'nothing here to solve with and nothing to edit. Everything '
    + 'already computed is here: the stream table, the profiles, the '
    + 'settings each unit was built with, and the assumptions. To change '
    + 'a parameter and see what happens, open the run in the server '
    + '(python -m ui.server) where this was exported from.'));
  // Which build produced THIS file. The run's own commit is on the
  // Assumptions tab and is a different thing: the commit it was solved
  // at. With several exports side by side this is what tells them
  // apart.
  const kv = make('dl', 'kv');
  for (const [key, value] of [
    ['Page built', (state.exported || '').replace('T', ' ')
      .replace('+00:00', ' UTC') || 'unknown'],
    ['From UI commit', ((state.uiCommit || '').slice(0, 12) || 'unknown')
      + (state.uiDirty ? ' + uncommitted changes' : '')],
  ]) {
    kv.appendChild(make('dt', null, key));
    kv.appendChild(make('dd', null, value));
  }
  panel.appendChild(kv);
  return panel;
}

/* ---------------------------------------------------- the Run button */
function offerable(entry) {
  return entry.runnable && entry.requires_met !== false;
}

function modelOptionLabel(entry) {
  const cost = entry.cost_min
    ? `  ${entry.cost_min < 1 ? entry.cost_min.toFixed(1)
      : Math.round(entry.cost_min)} min at 16 h` : '';
  const star = entry.recommended ? `  \u2605 ${entry.recommended}` : '';
  if (offerable(entry)) return `${entry.key}${cost}${star}`;
  if (!entry.runnable) return `${entry.key}  \u2014 view only`;
  return `${entry.key}  \u2014 needs ${entry.requires}`;
}

function whyNot(entry) {
  if (offerable(entry)) return '';
  if (!entry.runnable) return entry.blocked;
  return `${entry.key} needs ${entry.requires}, which is not installed `
    + `here. ${entry.notes}`;
}

/* A solve is a subprocess the server starts and the page watches. Three
 * things make that honest rather than a spinner: the cost is shown before
 * the click, from the measured wall times, scaled to the plant time asked;
 * the solver's own output streams into the page as it arrives, so a slow
 * solve looks different from a stuck one; and a config already solved
 * offers its run instead of solving it again. */

const PRESETS = {
  check: { hours: 1, points: 21,
    label: 'wiring check -- an hour of plant, enough to see it run' },
  full: { hours: 16, points: 161,
    label: 'full run -- 16 h, the time the reports quote' },
};

/* "scipy" and "LSODA" are the same backend under two names, and so are
 * "cvode" and "assimulo"; the estimate is only off-integrator when the
 * two genuinely differ. */
function sameIntegrator(measuredOn, asked) {
  const norm = name => {
    const key = String(name || '').toLowerCase();
    if (key.includes('scipy') || key.includes('lsoda')) return 'lsoda';
    if (key.includes('cvode') || key.includes('assimulo')) return 'cvode';
    if (key.includes('ida') || key.includes('dae')) return 'ida';
    return key;
  };
  return norm(measuredOn) === norm(asked);
}


/* The server says what is installed here; the hardcoded list is the
 * fallback for an exported copy, which has no server to ask. */
function integratorChoices() {
  if (state.integrators?.length) return state.integrators;
  return [
    { value: '', text: "the script's default", available: true },
    { value: 'cvode', text: 'CVode (Assimulo, ODE)', available: true },
    { value: 'ida', text: 'IDA (Assimulo, DAE)', available: true },
    { value: 'scipy', text: 'LSODA (SciPy, no Assimulo)', available: true },
  ];
}


function assimuloHere() {
  const cvode = integratorChoices().find(e => e.value === 'cvode');
  return !cvode || cvode.available !== false;
}


function defaultForm() {
  /* The run you are looking at, if it can be re-solved; otherwise the
   * registry's default (lite_recycle), not merely the first runnable
   * one -- which is lite, and quietly drops the recycle streams. */
  const run = state.data?.run || {};
  const offered = state.models.filter(offerable);
  const fallback = offered.find(m => m.is_default) || offered[0];
  const model = offered.some(m => m.key === run.model)
    ? run.model : (fallback?.key || 'lite_recycle');
  return {
    model,
    hours: run.runtime_s ? run.runtime_s / 3600 : 16,
    points: run.points || 161,
    integrator: run.solver?.integrator || '',
    rtol: '', atol: '', maxh: '',
    label: '',
  };
}

function formConfig() {
  const form = state.form;
  const solver = {};
  if (form.integrator) solver.integrator = form.integrator;
  for (const key of ['rtol', 'atol', 'maxh']) {
    if (form[key] !== '' && form[key] !== null) solver[key] = form[key];
  }
  return {
    model: form.model,
    runtime_s: Number(form.hours) * 3600,
    points: Number(form.points) || null,
    label: form.label,
    solver,
    overrides: { ...state.overrides },
  };
}

function field(label, node, hint) {
  const wrap = make('label', 'field');
  wrap.appendChild(make('span', null, label));
  wrap.appendChild(node);
  if (hint) wrap.appendChild(make('small', null, hint));
  return wrap;
}

function onForm(key, node, cast) {
  node.addEventListener('change', () => {
    state.form[key] = cast ? cast(node.value) : node.value;
    // The model and the integrator decide which warnings apply, so the
    // notes have to be rebuilt, not only the cost line -- otherwise the
    // panel quietly keeps describing the model you just moved off.
    if (key === 'model' || key === 'integrator') refreshModelNotes();
    refreshPlan();
  });
  return node;
}


/* What the chosen model is, and what it will do on the chosen
 * integrator. Rebuilt whenever either changes. */
function modelNotes(form) {
  const host = make('div');
  host.id = 'model-notes';
  const chosen = state.models.find(m => m.key === form.model);
  if (!chosen) return host;

  if (chosen.scipy_impractical && sameIntegrator('scipy', form.integrator)) {
    const stop = make('p', 'note');
    stop.appendChild(flagFor('warn', 'will not finish on LSODA'));
    stop.appendChild(document.createTextNode(
      ' Measured, not guessed: scipy always does a direct linear solve,'
      + ' so it builds a dense finite-difference Jacobian where this'
      + ' model asks for CVode with GMRES. full_recycle finished neither'
      + ' 300 s of plant in 69 min nor 10 s in 25 min \u2014 the floor is'
      + ' the first Jacobian, not the plant time.'
      + (assimuloHere()
        ? ' Use CVode, or full_mom, which answers the same mass question'
          + ' in minutes.'
        : ' CVode is not installed here (conda install -c conda-forge'
          + ' assimulo), so on this machine the answer is full_mom: the'
          + ' same mass question in minutes, as moments rather than a'
          + ' size distribution.')));
    host.appendChild(stop);
  } else if (chosen.wall_on
             && !sameIntegrator(chosen.wall_on, form.integrator)) {
    const warn = make('p', 'note');
    warn.appendChild(flagFor('warn', 'estimate is off-integrator'));
    warn.appendChild(document.createTextNode(
      ` The ${chosen.cost_min ? Math.round(chosen.cost_min) + ' min' : 'cost'}`
      + ` above was measured on ${chosen.wall_on}; this solve runs on `
      + `${(form.integrator || 'scipy').toUpperCase()}. Treat it as an`
      + ' order of magnitude, not a countdown.'));
    host.appendChild(warn);
  }

  const why = make('p', 'note');
  if (chosen.recommended) {
    why.appendChild(flagFor('good', chosen.recommended));
    why.appendChild(document.createTextNode(' '));
  }
  why.appendChild(document.createTextNode(chosen.notes || ''));
  host.appendChild(why);
  return host;
}


function refreshModelNotes() {
  const old = document.getElementById('model-notes');
  if (old) old.replaceWith(modelNotes(state.form));
}

function runPanel() {
  if (!state.form) state.form = defaultForm();
  const form = state.form;
  const panel = make('div', 'panel run-panel');
  panel.appendChild(heading('Solve',
    'One solve, one process. The model scripts rewrite the unit modules '
    + 'as they import, so a process that has loaded one model cannot be '
    + 'trusted with another -- which is why every model is solved out of '
    + 'process and the page only watches.'));

  const row = make('div', 'controls');

  const model = make('select');
  for (const entry of state.models) {
    const option = make('option', null, modelOptionLabel(entry));
    option.value = entry.key;
    option.disabled = !offerable(entry);
    /* The reason lives on the option's title as well as in the line
     * under the dropdown, because a disabled option cannot be selected
     * and so can never put its reason there. */
    option.title = whyNot(entry) || entry.notes || '';
    if (entry.key === form.model) option.selected = true;
    model.appendChild(option);
  }
  row.appendChild(field('model', onForm('model', model)));

  const hours = Object.assign(make('input'), {
    type: 'number', min: '0.05', step: '0.5', value: String(form.hours),
  });
  row.appendChild(field('plant time [h]',
    onForm('hours', hours, Number)));

  const points = Object.assign(make('input'), {
    type: 'number', min: '2', step: '10', value: String(form.points),
  });
  row.appendChild(field('saved points', onForm('points', points, Number),
    'how many times the profiles record, not the solver step'));

  const integrator = make('select');
  for (const entry of integratorChoices()) {
    const option = make('option', null,
      entry.text + (entry.available ? '' : ` \u2014 needs ${entry.requires}`));
    option.value = entry.value;
    option.disabled = !entry.available;
    if (entry.value === form.integrator) option.selected = true;
    integrator.appendChild(option);
  }
  row.appendChild(field('integrator', onForm('integrator', integrator)));

  for (const [key, hint] of [['rtol', '1e-6'], ['atol', '1e-8'],
    ['maxh', 'seconds']]) {
    const input = Object.assign(make('input'), {
      type: 'text', value: form[key] === '' ? '' : String(form[key]),
      placeholder: hint, size: 7,
    });
    row.appendChild(field(key, onForm(key, input,
      v => (v.trim() === '' ? '' : Number(v)))));
  }

  const label = Object.assign(make('input'), {
    type: 'text', value: form.label, placeholder: 'what this run is for',
  });
  row.appendChild(field('label', onForm('label', label)));
  panel.appendChild(row);

  // Under the controls, not above them: what the chosen model is for,
  // in its own words, so picking one is an informed click rather than a
  // guess from a key and a number of minutes.
  panel.appendChild(modelNotes(form));

  const presets = make('div', 'controls');
  for (const [key, preset] of Object.entries(PRESETS)) {
    const button = make('button', 'ghost', preset.label);
    button.addEventListener('click', () => {
      state.form.hours = preset.hours;
      state.form.points = preset.points;
      render();
      refreshPlan();
    });
    presets.appendChild(button);
  }
  panel.appendChild(presets);

  /* the cost line, filled by refreshPlan */
  const cost = make('p', 'note cost', 'working out what this would cost...');
  cost.id = 'run-cost';
  panel.appendChild(cost);

  const actions = make('div', 'controls');
  const go = make('button', 'primary', 'Run');
  go.id = 'run-go';
  go.addEventListener('click', () => startRun(false));
  actions.appendChild(go);

  const again = make('button', 'ghost', 'Solve again anyway');
  again.id = 'run-again';
  again.hidden = true;
  again.addEventListener('click', () => startRun(true));
  actions.appendChild(again);

  const stop = make('button', 'ghost danger', 'Stop');
  stop.id = 'run-stop';
  stop.hidden = true;
  stop.addEventListener('click', cancelRun);
  actions.appendChild(stop);
  panel.appendChild(actions);

  panel.appendChild(jobPanel());
  return panel;
}

function jobPanel() {
  const wrap = make('div', 'job');
  wrap.id = 'run-job';
  const job = state.job;
  if (!job) {
    wrap.hidden = true;
    return wrap;
  }
  const kind = { done: 'good', failed: 'bad', cancelled: 'warn',
    'timed out': 'bad' }[job.status] || 'plain';
  const head = make('div', 'job-head');
  head.appendChild(flagFor(kind, job.status));
  head.appendChild(make('b', null, `${job.model} -- run ${job.run_id}`));
  const elapsed = `${(job.elapsed_s / 60).toFixed(2)} min`;
  const cap = `${(job.cap_s / 60).toFixed(0)} min cap`;
  head.appendChild(make('span', 'sub',
    job.live ? `${elapsed} elapsed, ${cap}` : elapsed));
  wrap.appendChild(head);

  if (job.message) wrap.appendChild(make('p', 'note', job.message));
  if (job.live) {
    const bar = make('div', 'bar');
    const fill = make('div', 'bar-fill');
    fill.style.width =
      `${Math.min(100, (job.elapsed_s / job.cap_s) * 100).toFixed(1)}%`;
    bar.appendChild(fill);
    wrap.appendChild(bar);
  }
  const log = make('pre', 'log', job.log || '');
  log.id = 'run-log';
  wrap.appendChild(log);
  return wrap;
}

function setSummary() {
  const run = state.data?.run || {};
  const provenance = run.provenance || {};
  const note = run.solver_note || {};
  $('#run-summary').textContent =
    `${run.model} · ${(run.runtime_s / 3600).toFixed(1)} h`
    // An imported run has no saved-point count: it is one final-time
    // stream table, not a profile. Say that rather than "null points".
    + (run.points ? ` · ${run.points} points` : ' · final time only')
    + (note.states ? ` · ${note.states} states` : '')
    + (provenance.wall_s
      ? ` · ${(provenance.wall_s / 60).toFixed(2)} min wall` : '')
    + (run.status === 'ok' ? '' : ` · ${(run.status || '?').toUpperCase()}`)
    + (Object.keys(run.overrides || {}).length
      ? ` · ${Object.keys(run.overrides).length} override(s)` : '')
    + (state.offline ? ' · exported copy' : '');
}

async function loadRegistry() {
  if (!state.runId) return;
  try {
    state.registry = await getJSON(`/api/parameters/${state.runId}`);
  } catch (error) {
    state.registry = null;
  }
}

async function refreshPlan() {
  const cost = $('#run-cost');
  if (!cost) return;
  try {
    const plan = await postJSON('/api/plan', formConfig());
    state.plan = plan;
    const again = $('#run-again');
    const go = $('#run-go');
    const parts = [];
    if (plan.estimate_min) {
      parts.push(`about ${plan.estimate_min.toFixed(1)} min`
        + (plan.measured_min
          ? ` (measured ${plan.measured_min} min for 16 h`
            + (plan.measured_on ? ` on ${plan.measured_on}` : '') + ')'
          : ''));
    }
    if (plan.states) parts.push(`${plan.states} states`);
    parts.push(`stopped at ${plan.cap_min} min`);
    if (plan.cached) {
      parts.push('this exact config is already solved -- Run opens it');
      if (again) again.hidden = false;
    } else if (again) {
      again.hidden = true;
    }
    cost.textContent = parts.join(' \u00b7 ');
    if (go) {
      go.disabled = !plan.runnable || Boolean(state.job?.live);
      go.textContent = plan.cached ? 'Open the solved run' : 'Run';
    }
  } catch (error) {
    cost.textContent = `could not work out the cost: ${error.message}`;
  }
}

async function startRun(force) {
  const go = $('#run-go');
  if (go) go.disabled = true;
  try {
    const answer = await postJSON('/api/jobs', { ...formConfig(), force });
    if (!answer.started && answer.cached) {
      await refreshRuns();
      await loadRun(answer.cached);
      render();
      return;
    }
    state.job = { ...answer, log: '' };
    render();
    watchJob(answer.id);
  } catch (error) {
    state.job = { status: 'failed', message: error.message, run_id: '--',
      model: state.form.model, elapsed_s: 0, cap_s: 1, live: false, log: '' };
    render();
  }
}

function watchJob(jobId) {
  if (state.poll) clearInterval(state.poll);
  const tick = async () => {
    let job;
    try {
      job = await getJSON(`/api/jobs/${jobId}`);
    } catch (error) {
      clearInterval(state.poll);
      state.poll = null;
      return;
    }
    const wasLive = state.job?.live;
    state.job = job;
    paintJob();
    if (!job.live) {
      clearInterval(state.poll);
      state.poll = null;
      if (wasLive && job.status === 'done') {
        await refreshRuns();
        await loadRun(job.run_id);
      }
      render();
    }
  };
  state.poll = setInterval(tick, 1200);
  tick();
}

/* Repaint only the job block while a solve runs: re-rendering the tab would
 * take the focus out of whatever field is being edited. */
function paintJob() {
  const current = $('#run-job');
  if (!current) return;
  const fresh = jobPanel();
  const log = fresh.querySelector('#run-log');
  const atBottom = (() => {
    const old = current.querySelector('#run-log');
    if (!old) return true;
    return old.scrollTop + old.clientHeight >= old.scrollHeight - 24;
  })();
  current.replaceWith(fresh);
  if (log && atBottom) log.scrollTop = log.scrollHeight;
  const stop = $('#run-stop');
  if (stop) stop.hidden = !state.job?.live;
  const go = $('#run-go');
  if (go) go.disabled = Boolean(state.job?.live) || !state.plan?.runnable;
}

async function cancelRun() {
  if (!state.job?.id) return;
  try {
    state.job = await postJSON(`/api/jobs/${state.job.id}/cancel`, {});
    paintJob();
  } catch (error) {
    /* it finished between the click and the post; the poll will catch up */
  }
}

function renderSolver() {
  const host = $('#panel-solver');
  host.textContent = '';
  const run = state.data.run || {};

  if (state.offline) {
    host.appendChild(offlineNote());
  } else {
    host.appendChild(editsBar());
    host.appendChild(runPanel());
    refreshPlan();
  }
  if (state.job?.live) {
    const stop = $('#run-stop');
    if (stop) stop.hidden = false;
  }

  const current = make('div', 'panel');
  current.appendChild(make('h2', null, 'This run'));
  const kv = make('dl', 'kv');
  const note = run.solver_note || {};
  const solver = run.solver || {};
  for (const [key, value] of [
    ['Model', run.model],
    ['Integrator', solver.integrator || 'the script\'s default'],
    ['Linear solver', note.linear_solver || '--'],
    ['Tolerances', `rtol ${solver.rtol ?? 'script'} · `
      + `atol ${solver.atol ?? 'script'} · maxh ${solver.maxh ?? 'script'}`],
    ['Simulated time', `${(run.runtime_s / 3600).toFixed(2)} h`],
    ['Saved points', run.points ?? 'final time only'],
    ['States', note.states ?? '--'],
    ['Live links', note.links ?? '--'],
    ['Transfer law', transferLaw(note)],
    ['Wall time', run.provenance?.wall_s
      ? `${(run.provenance.wall_s / 60).toFixed(2)} min` : '--'],
    ['Build fingerprint', run.fingerprint || '--'],
    ['Overrides', Object.keys(run.overrides || {}).length
      ? JSON.stringify(run.overrides) : 'none'],
  ]) {
    kv.appendChild(make('dt', null, key));
    kv.appendChild(dd(value));
  }
  current.appendChild(kv);
  // An imported run carries the stream values of whatever wrote its
  // JSON. Where that file's own wall time and the registry's disagree
  // by more than a factor of two, they are not the same run, and the
  // plant time shown above is the registry's assumption -- which is
  // the one thing a reader would never guess. Say it here rather than
  // let the row read as measured.
  const mismatch = run.provenance?.mismatch;
  if (mismatch) {
    const warn = make('p', 'note');
    warn.appendChild(flagFor('warn', 'imported from a different run'));
    warn.appendChild(document.createTextNode(` ${mismatch}.`));
    if (run.provenance.source_file) {
      warn.appendChild(document.createTextNode(
        ` Source: ${run.provenance.source_file}.`));
    }
    current.appendChild(warn);
  }
  host.appendChild(current);

  const models = make('div', 'panel');
  models.appendChild(heading('Models, and what a solve costs',
    'Wall times are the measured ones from the script docstrings, for '
    + 'the 16 h run, on the integrator the column names and on the '
    + 'machine that wrote the docstring -- almost all of them CVode. '
    + 'They are the right order of magnitude and not a promise: a solve '
    + 'on LSODA, or on other hardware, can be several times either way. '
    + 'A model the Run button does not drive says why in its own row.'));
  const table = make('table');
  table.appendChild(headerRow(['model', 'tier', 'coupling', 'integrator',
    'wall [min]', 'states', 'runnable', ['what it assumes', 'wrap']]));
  const body = make('tbody');
  for (const model of state.models) {
    const row = make('tr');
    row.appendChild(make('th', null, model.key));
    row.appendChild(make('td', null, model.tier));
    row.appendChild(make('td', null, model.mode));
    row.appendChild(make('td', null, model.integrator));
    row.appendChild(numeric(model.wall_min));
    row.appendChild(numeric(model.states));
    const cell = make('td');
    cell.appendChild(flagFor(model.runnable ? 'good' : 'plain',
      model.runnable ? 'yes' : 'view only'));
    row.appendChild(cell);
    row.appendChild(make('td', 'wrap', model.notes));
    if (model.key === run.model) row.style.fontWeight = '600';
    body.appendChild(row);
  }
  table.appendChild(body);
  models.appendChild(table);
  host.appendChild(models);

  const log = make('div', 'panel');
  log.appendChild(make('h2', null, 'The script\'s own report'));
  log.appendChild(Object.assign(make('pre', 'report'),
    { textContent: state.data.report || '(none)' }));
  host.appendChild(log);
}

start().catch(error => {
  document.body.appendChild(Object.assign(document.createElement('pre'),
    { className: 'report', textContent: `failed to start: ${error}` }));
});
