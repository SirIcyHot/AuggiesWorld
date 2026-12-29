/* A small SVG line chart: time on x, one measure on y, never two y-scales.
 *
 * Built by hand rather than with a library so the page stays dependency-free
 * and opens from a file:// URL with no install. Every chart ships a
 * crosshair and tooltip, direct labels at the line ends, a legend when there
 * is more than one series, and a table view -- the last three are what
 * relieve the sub-3:1 contrast of some palette slots, so they are not
 * optional decoration.
 */

const NS = 'http://www.w3.org/2000/svg';

function el(name, attrs = {}, text) {
  const node = document.createElementNS(NS, name);
  for (const [key, value] of Object.entries(attrs)) {
    if (value !== null && value !== undefined) node.setAttribute(key, value);
  }
  if (text !== undefined) node.textContent = text;
  return node;
}

export function formatValue(value, digits = 4) {
  if (value === null || value === undefined || Number.isNaN(value)) return '--';
  const size = Math.abs(value);
  if (size === 0) return '0';
  if (size < 1e-4 || size >= 1e6) return value.toExponential(Math.max(digits - 2, 1));
  return Number(value.toPrecision(digits)).toString();
}

/* Pleasant axis ticks: 1, 2, 5 x 10^n inside the range. */
function ticks(min, max, count = 5) {
  if (!(max > min)) return [min];
  const raw = (max - min) / count;
  const magnitude = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map(m => m * magnitude)
    .find(s => (max - min) / s <= count * 1.4) || magnitude * 10;
  const out = [];
  for (let t = Math.ceil(min / step) * step; t <= max + step * 1e-9; t += step) {
    out.push(Math.abs(t) < step * 1e-9 ? 0 : t);
  }
  return out;
}

function logTicks(min, max) {
  const out = [];
  const lo = Math.floor(Math.log10(min));
  const hi = Math.ceil(Math.log10(max));
  for (let p = lo; p <= hi; p += 1) {
    const value = Math.pow(10, p);
    if (value >= min * 0.999 && value <= max * 1.001) out.push(value);
  }
  if (out.length < 2) return [min, max];
  // One label per decade is right for six decades and illegible for
  // sixty: thin to at most eight so the labels never overlap.
  const most = 8;
  if (out.length > most) {
    const step = Math.ceil(out.length / most);
    return out.filter((_, i) => i % step === 0 || i === out.length - 1);
  }
  return out;
}

/* One tooltip element, reused: a chart per unit means many charts. */
let tip;
function tooltip() {
  if (!tip) {
    tip = document.createElement('div');
    tip.className = 'tooltip';
    tip.hidden = true;
    document.body.appendChild(tip);
  }
  return tip;
}

export function hideTooltip() {
  if (tip) tip.hidden = true;
}

/**
 * Draw a line chart into `figure`.
 *
 * options:
 *   series   [{name, colour, points: [[x, y], ...], dashed}]
 *   xLabel, yLabel   axis titles, units included
 *   logY     log scale on y (for flows spanning decades)
 *   height   plot height in px, default 180
 *   labelEnds  put each series' name at its right-hand end (default true
 *              when 4 series or fewer)
 */
export function lineChart(figure, options) {
  const series = (options.series || []).filter(s => s.points && s.points.length);
  const body = figure.querySelector('.chart-body') || figure;
  body.textContent = '';
  if (!series.length) {
    const none = document.createElement('p');
    none.className = 'empty';
    none.textContent = 'no data in this run';
    body.appendChild(none);
    return;
  }

  /* The viewBox is close to the on-screen width of one panel, so a 10-unit
   * font renders at about 10px rather than being shrunk to 7. */
  const box = options.width || 470;
  const height = options.height || 180;
  const labelEnds = options.labelEnds ?? series.length <= 4;
  // A log axis labels decades: "1.0e-6" and "0.0001" are half again as
  // wide as the "0.1" a linear axis gets, and at left: 48 they ran into
  // the rotated axis title.
  const pad = {
    top: 8, right: labelEnds ? 44 : 10,
    bottom: 26, left: options.logY ? 62 : 48,
  };
  const plotWidth = box - pad.left - pad.right;
  const plotHeight = height - pad.top - pad.bottom;

  let xMin = Infinity, xMax = -Infinity, yMin = Infinity, yMax = -Infinity;
  for (const s of series) {
    for (const [x, y] of s.points) {
      if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
      if (x < xMin) xMin = x;
      if (x > xMax) xMax = x;
      if (y < yMin) yMin = y;
      if (y > yMax) yMax = y;
    }
  }
  if (!Number.isFinite(xMin)) { xMin = 0; xMax = 1; }
  if (!Number.isFinite(yMin)) { yMin = 0; yMax = 1; }

  /* Log y, when asked for.
   *
   * It used to need yMin > 0 and a span of two decades, so it did
   * nothing at all on the plots it was meant for: a startup profile
   * begins at exactly zero (crystals.F is 0 at t = 0 in every run), so
   * yMin was 0 and the toggle was dead. A series is now plotted on a
   * log axis whenever it has any positive value, with the floor at the
   * smallest positive one and anything at or below zero drawn on that
   * floor. Where nothing is positive there is no log axis to draw and
   * the caller is told so, rather than the button doing nothing. */
  let logFloor = Infinity;
  for (const s of series) {
    for (const [, y] of s.points) {
      if (Number.isFinite(y) && y > 0 && y < logFloor) logFloor = y;
    }
  }
  const canLog = Number.isFinite(logFloor) && logFloor > 0;
  const useLog = !!options.logY && canLog;
  if (useLog) {
    /* Floor the axis a fixed number of decades below the top, not at
     * the smallest positive number in the array.
     *
     * An integrator leaves dust: CR02R's E crystals pass through
     * 1.5e-315 -- a denormal -- on their way up from zero, and CR01H's
     * F through 8.9e-163. Scaling to those gives an axis 300 decades
     * tall whose labels overlap into a black smear and whose real data
     * is one flat line at the top. Six decades covers the rise and
     * anything below is drawn on the floor, where it belongs: it is
     * numerically zero, not a small measurement. */
    const DECADES = 6;
    yMin = Math.max(logFloor, yMax / Math.pow(10, DECADES));
    if (yMax <= yMin) yMax = yMin * 10;
  }
  if (!useLog) {
    if (yMin > 0) yMin = 0;                // a flow is read against zero
    if (yMax === yMin) yMax = yMin + 1;
    const headroom = (yMax - yMin) * 0.06;
    yMax += headroom;
  }

  const sx = x => pad.left + (xMax === xMin ? 0
    : (x - xMin) / (xMax - xMin) * plotWidth);
  const sy = useLog
    ? y => pad.top + plotHeight * (1 - (Math.log10(Math.max(y, yMin)) - Math.log10(yMin))
        / (Math.log10(yMax) - Math.log10(yMin) || 1))
    : y => pad.top + plotHeight * (1 - (y - yMin) / (yMax - yMin || 1));

  const svg = el('svg', {
    class: 'chart', viewBox: `0 0 ${box} ${height}`,
    preserveAspectRatio: 'xMidYMid meet', role: 'img',
    'aria-label': options.title || 'time series',
  });

  const yValues = useLog ? logTicks(yMin, yMax) : ticks(yMin, yMax, 4);
  for (const value of yValues) {
    const y = sy(value);
    svg.appendChild(el('line', {
      class: 'grid-line', x1: pad.left, x2: pad.left + plotWidth, y1: y, y2: y,
    }));
    svg.appendChild(el('text', {
      x: pad.left - 6, y: y + 3, 'text-anchor': 'end',
    }, formatValue(value, 3)));
  }
  for (const value of ticks(xMin, xMax, 5)) {
    const x = sx(value);
    svg.appendChild(el('text', {
      x, y: height - pad.bottom + 14, 'text-anchor': 'middle',
    }, formatValue(value, 3)));
  }
  // The frame goes round the PLOT AREA, not round the panel: a border on
  // the outer box fences in the axis labels, the title and the legend,
  // which is a card, not a chart. Drawn before the series so the data
  // sits on top of it.
  svg.appendChild(el('rect', {
    class: 'plot-frame', x: pad.left, y: pad.top,
    width: plotWidth, height: plotHeight,
  }));
  svg.appendChild(el('line', {
    class: 'axis-line', x1: pad.left, x2: pad.left + plotWidth,
    y1: sy(useLog ? yMin : Math.max(yMin, 0)), y2: sy(useLog ? yMin : Math.max(yMin, 0)),
  }));
  svg.appendChild(el('text', {
    class: 'axis-title', x: pad.left + plotWidth / 2, y: height - 2,
    'text-anchor': 'middle',
  }, options.xLabel || ''));
  svg.appendChild(el('text', {
    class: 'axis-title', x: 10, y: pad.top + plotHeight / 2,
    'text-anchor': 'middle',
    transform: `rotate(-90 10 ${pad.top + plotHeight / 2})`,
  }, options.yLabel || ''));

  series.forEach((s, index) => {
    const d = s.points
      .filter(([x, y]) => Number.isFinite(x) && Number.isFinite(y))
      .map(([x, y], i) => `${i ? 'L' : 'M'}${sx(x).toFixed(2)} ${sy(y).toFixed(2)}`)
      .join(' ');
    svg.appendChild(el('path', {
      class: 'series', d, stroke: s.colour || 'var(--ink-series)',
      'stroke-dasharray': s.dashed ? '5 3' : null,
    }));
    if (labelEnds) {
      const last = s.points[s.points.length - 1];
      svg.appendChild(el('text', {
        class: 'end-label', x: pad.left + plotWidth + 6,
        y: sy(last[1]) + 3 + (s.labelOffset || 0), fill: s.colour || null,
      }, s.name));
    }
  });

  /* Hover layer: a crosshair at the nearest x, with every series' value. */
  const crosshair = el('line', {
    class: 'crosshair', y1: pad.top, y2: pad.top + plotHeight,
    x1: -10, x2: -10,
  });
  svg.appendChild(crosshair);
  const markers = el('g');
  svg.appendChild(markers);

  const hit = el('rect', {
    x: pad.left, y: pad.top, width: plotWidth, height: plotHeight,
    fill: 'transparent', style: 'cursor: crosshair',
  });
  svg.appendChild(hit);

  const xs = series[0].points.map(p => p[0]);
  hit.addEventListener('pointermove', event => {
    const rect = svg.getBoundingClientRect();
    const scale = box / rect.width;
    const px = (event.clientX - rect.left) * scale;
    const target = xMin + (px - pad.left) / plotWidth * (xMax - xMin);
    let nearest = 0;
    for (let i = 1; i < xs.length; i += 1) {
      if (Math.abs(xs[i] - target) < Math.abs(xs[nearest] - target)) nearest = i;
    }
    const x = xs[nearest];
    crosshair.setAttribute('x1', sx(x));
    crosshair.setAttribute('x2', sx(x));
    markers.textContent = '';
    const lines = [];
    for (const s of series) {
      const point = s.points[nearest] || s.points.find(p => p[0] === x);
      if (!point) continue;
      markers.appendChild(el('circle', {
        class: 'marker', cx: sx(point[0]), cy: sy(point[1]), r: 4,
        fill: s.colour || 'var(--ink-series)',
      }));
      lines.push(`${s.name.padEnd(10)} ${formatValue(point[1])}`);
    }
    const node = tooltip();
    node.hidden = false;
    node.innerHTML = `<b>${options.xLabel || 'x'} = ${formatValue(x, 4)}</b>`
      + lines.map(t => t.replace(/ /g, '&nbsp;')).join('<br>');
    node.style.left = `${Math.min(event.clientX + 14, innerWidth - 310)}px`;
    node.style.top = `${Math.min(event.clientY + 14, innerHeight - 120)}px`;
  });
  hit.addEventListener('pointerleave', () => {
    hideTooltip();
    crosshair.setAttribute('x1', -10);
    crosshair.setAttribute('x2', -10);
    markers.textContent = '';
  });

  body.appendChild(svg);
  // So the Log y button can say why it did nothing on a plot where
  // every value is zero, instead of looking broken.
  figure.dataset.logAvailable = String(canLog);
  figure.dataset.logApplied = String(useLog);

  if (series.length > 1) {
    const legend = document.createElement('div');
    legend.className = 'legend';
    for (const s of series) {
      const key = document.createElement('span');
      key.className = 'key';
      const swatch = document.createElement('i');
      swatch.style.background = s.colour || 'var(--ink-series)';
      key.appendChild(swatch);
      key.appendChild(document.createTextNode(s.name));
      legend.appendChild(key);
    }
    body.appendChild(legend);
  }
}

/** The same series as a table -- identity without relying on colour. */
export function seriesTable(series, xLabel) {
  const table = document.createElement('table');
  const head = document.createElement('tr');
  head.appendChild(Object.assign(document.createElement('th'),
    { textContent: xLabel }));
  for (const s of series) {
    head.appendChild(Object.assign(document.createElement('th'),
      { textContent: s.name }));
  }
  const thead = document.createElement('thead');
  thead.appendChild(head);
  table.appendChild(thead);

  const tbody = document.createElement('tbody');
  const rows = series[0] ? series[0].points.length : 0;
  for (let i = 0; i < rows; i += 1) {
    const tr = document.createElement('tr');
    tr.appendChild(Object.assign(document.createElement('th'),
      { textContent: formatValue(series[0].points[i][0], 5) }));
    for (const s of series) {
      const td = document.createElement('td');
      td.className = 'num';
      td.textContent = s.points[i] ? formatValue(s.points[i][1]) : '--';
      tr.appendChild(td);
    }
    tbody.appendChild(tr);
  }
  table.appendChild(tbody);
  return table;
}

/** Comma-separated values for the plotted series. */
export function seriesCsv(series, xLabel) {
  const header = [xLabel, ...series.map(s => s.name)].join(',');
  const rows = [];
  const count = series[0] ? series[0].points.length : 0;
  for (let i = 0; i < count; i += 1) {
    rows.push([series[0].points[i][0],
      ...series.map(s => (s.points[i] ? s.points[i][1] : ''))].join(','));
  }
  return [header, ...rows].join('\n');
}
