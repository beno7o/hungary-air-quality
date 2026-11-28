"use strict";

// ---------- configuration ----------
const POLLUTANTS = {
  "PM10": {
    lines: [{ v: 45, label: "WHO daily guideline" }, { v: 50, label: "EU daily limit" }, { v: 75, label: "Smog information level" }],
    bands: [
      { max: 45, status: "good", text: "Within WHO guideline" },
      { max: 50, status: "warning", text: "Above WHO guideline" },
      { max: 75, status: "serious", text: "Above EU daily limit" },
      { max: Infinity, status: "critical", text: "Smog-alert level" },
    ],
  },
  "PM2.5": {
    lines: [{ v: 15, label: "WHO daily guideline" }, { v: 25, label: "EU daily limit from 2030" }],
    bands: [
      { max: 15, status: "good", text: "Within WHO guideline" },
      { max: 25, status: "warning", text: "Above WHO guideline" },
      { max: 50, status: "serious", text: "Above 2030 EU daily limit" },
      { max: Infinity, status: "critical", text: "Very high" },
    ],
  },
  "NO2": {
    lines: [{ v: 25, label: "WHO daily guideline" }, { v: 50, label: "EU daily limit from 2030" }],
    bands: [
      { max: 25, status: "good", text: "Within WHO guideline" },
      { max: 50, status: "warning", text: "Above WHO guideline" },
      { max: 100, status: "serious", text: "Above 2030 EU daily limit" },
      { max: Infinity, status: "critical", text: "Very high" },
    ],
  },
};
const ICONS = { good: "●", warning: "▲", serious: "◆", critical: "■", none: "○" };
const FEATURE_LABELS = {
  t_mean: "Mean temperature", t_min: "Minimum temperature", t_max: "Maximum temperature",
  t_range: "Day-night temperature range", rh_mean: "Humidity", precip: "Rain", pressure: "Air pressure",
  wind_mean: "Mean wind speed", wind_min: "Calmest hour", wind_u: "Wind from west/east",
  wind_v: "Wind from south/north", radiation: "Sunshine", blh_mean: "Mixing-layer height",
  blh_min: "Night-time mixing-layer height", hdd: "Heating demand", precip_prev: "Rain yesterday",
  wind_mean_prev: "Wind yesterday", t_mean_change: "Temperature change since yesterday",
  hdd_3d: "Heating demand (3 days)", doy_sin: "Time of year (sin)", doy_cos: "Time of year (cos)",
  dow: "Day of week", weekend: "Weekend", station_id: "Station", station_type_id: "Station type",
  station_area_id: "Station area", y_lag1: "Yesterday's level", y_lag2: "Level 2 days ago",
  y_roll7: "Last week's average",
};
const UNIT = "µg/m³";

const state = { pollutant: "PM10", station: null, data: {} };
const charts = {};
let map, markerLayer;

// ---------- helpers ----------
const $ = (id) => document.getElementById(id);
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const fmt = (v, d = 1) => (v === null || v === undefined || Number.isNaN(v) ? "–" : Number(v).toFixed(d));
const pct = (logRatio) => 100 * (Math.exp(logRatio) - 1);
const signed = (v, d = 1) => (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(d);
const seasonLabel = (s) => `${s}/${String(s + 1).slice(2)}`;
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

async function getJSON(path) {
  const r = await fetch(path, { cache: "no-cache" });
  if (!r.ok) throw new Error(`${path}: ${r.status}`);
  return r.json();
}

function band(pollutant, value) {
  if (value === null || value === undefined) return { status: "none", text: "No recent data" };
  return POLLUTANTS[pollutant].bands.find((b) => value <= b.max);
}

function statusColor(status) {
  return status === "none" ? css("--series-neutral") : css(`--${status}`);
}

function statusHTML(b) {
  return `<span class="status"><span class="icon" style="color:${statusColor(b.status)}">${ICONS[b.status]}</span>${esc(b.text)}</span>`;
}

function legendHTML(items) {
  return items.map((i) => {
    const cls = i.kind === "line" ? "swatch line" : i.kind === "dash" ? "swatch dash" : "swatch";
    const style = i.kind === "dash" ? `border-color:${i.color}` : `background:${i.color}`;
    return `<span class="key"><span class="${cls}" style="${style}"></span>${esc(i.label)}</span>`;
  }).join("");
}

function tableHTML(headers, rows) {
  const th = headers.map((h) => `<th>${esc(h)}</th>`).join("");
  const tr = rows.map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("");
  return `<table><thead><tr>${th}</tr></thead><tbody>${tr}</tbody></table>`;
}

function baseOptions(extra = {}) {
  const grid = css("--grid"), muted = css("--text-muted");
  return Object.assign({
    responsive: true,
    maintainAspectRatio: false,
    animation: false,
    interaction: { mode: "index", intersect: false },
    plugins: {
      legend: { display: false },
      tooltip: {
        backgroundColor: css("--surface-1"), titleColor: css("--text-primary"), bodyColor: css("--text-secondary"),
        borderColor: css("--axis"), borderWidth: 1, padding: 10, cornerRadius: 8,
        filter: (item) => !item.dataset.noTooltip && item.parsed.y !== null,
      },
    },
    scales: {
      x: { grid: { color: grid, drawTicks: false }, border: { color: css("--axis") }, ticks: { color: muted, maxRotation: 0, autoSkipPadding: 16 } },
      y: { grid: { color: grid, drawTicks: false }, border: { display: false }, ticks: { color: muted, padding: 6 } },
    },
  }, extra);
}

function draw(id, config) {
  if (charts[id]) charts[id].destroy();
  charts[id] = new Chart($(id), config);
}

function refLine(value, label, color, n) {
  return { label, data: Array(n).fill(value), borderColor: color, borderWidth: 1, borderDash: [4, 4],
           pointRadius: 0, pointHoverRadius: 0, fill: false, noTooltip: true };
}

// ---------- section: now ----------
function latest(series) {
  for (let i = series.length - 1; i >= 0; i--) if (series[i].value !== null) return series[i];
  return null;
}

function stationLive(code, pollutant = state.pollutant) {
  const s = state.data.live && state.data.live.stations[code];
  return s ? s[pollutant] : null;
}

function renderTiles() {
  const p = state.pollutant, stations = state.data.stations;
  let reporting = 0, above = 0, worst = null, lastDate = null;
  for (const st of stations) {
    const l = stationLive(st.station);
    if (!l) continue;
    const last = latest(l.recent);
    if (last) {
      reporting++;
      if (last.value > POLLUTANTS[p].lines[0].v) above++;
      if (!lastDate || last.date > lastDate) lastDate = last.date;
    }
    const tm = l.forecast[1];
    if (tm && (!worst || tm.value > worst.value)) worst = { ...tm, name: st.name };
  }
  const tiles = [
    { label: "Stations reporting", value: reporting, note: lastDate ? `latest day measured: ${lastDate}` : "" },
    { label: `Above the WHO daily guideline`, value: `${above} of ${reporting}`, note: `${POLLUTANTS[p].lines[0].v} ${UNIT}, latest day` },
    { label: "Highest forecast for tomorrow", value: worst ? `${fmt(worst.value, 0)} ${UNIT}` : "–", note: worst ? worst.name : "" },
  ];
  $("tiles").innerHTML = tiles.map((t) =>
    `<div class="tile"><div class="label">${esc(t.label)}</div><div class="value">${esc(t.value)}</div><div class="note">${esc(t.note)}</div></div>`).join("");
}

function renderMap() {
  if (!map) {
    map = L.map("map", { scrollWheelZoom: false }).setView([47.2, 19.4], 7);
    L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 13, attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
    }).addTo(map);
    markerLayer = L.layerGroup().addTo(map);
    const pts = state.data.stations.map((s) => [s.lat, s.lon]);
    if (pts.length) map.fitBounds(pts, { padding: [20, 20] });
  }
  markerLayer.clearLayers();
  const p = state.pollutant;
  for (const st of state.data.stations) {
    const l = stationLive(st.station);
    const last = l ? latest(l.recent) : null;
    const b = band(p, last ? last.value : null);
    const selected = st.station === state.station;
    const m = L.circleMarker([st.lat, st.lon], {
      radius: selected ? 11 : 8, weight: selected ? 3 : 2,
      color: selected ? css("--text-primary") : css("--surface-1"),
      fillColor: statusColor(b.status), fillOpacity: l ? 1 : 0.5,
    });
    const val = last ? `${fmt(last.value)} ${UNIT} on ${last.date}` : "no recent data";
    m.bindTooltip(`<strong>${esc(st.name)}</strong><br>${p}: ${val}<br>${ICONS[b.status]} ${esc(b.text)}`);
    m.on("click", () => selectStation(st.station));
    m.addTo(markerLayer);
  }
  const bands = POLLUTANTS[p].bands;
  $("map-legend").innerHTML = bands.map((b, i) => {
    const lo = i === 0 ? 0 : bands[i - 1].max;
    const range = b.max === Infinity ? `> ${lo}` : `${lo}–${b.max}`;
    return `<span class="key">${statusHTML(b)}<span>${range} ${UNIT}</span></span>`;
  }).join("") + `<span class="key">${statusHTML({ status: "none", text: "No recent data" })}</span>`;
}

function selectStation(code) {
  state.station = code;
  renderMap();
  renderStation();
}

function renderStation() {
  const p = state.pollutant;
  const st = state.data.stations.find((s) => s.station === state.station);
  const l = stationLive(state.station);
  $("station-title").textContent = st ? st.name : "Station";
  $("station-sub").textContent = st ? `${st.station} · ${st.station_type} station, ${st.station_area} area · ${p}` : "";
  if (!l) {
    draw("station-chart", { type: "line", data: { labels: [], datasets: [] }, options: baseOptions() });
    draw("drivers-chart", { type: "bar", data: { labels: [], datasets: [] }, options: baseOptions() });
    $("station-legend").innerHTML = `<span>No ${p} measurements or forecast for this station. Pick another station on the map.</span>`;
    $("drivers-sub").textContent = "";
    $("station-table").innerHTML = "";
    return;
  }
  const labels = l.recent.map((r) => r.date).concat(l.forecast.map((f) => f.date));
  const nObs = l.recent.length, n = labels.length;
  const observed = l.recent.map((r) => r.value).concat(Array(l.forecast.length).fill(null));
  const lastObs = latest(l.recent);
  const fc = Array(n).fill(null), lo = Array(n).fill(null), hi = Array(n).fill(null);
  if (lastObs && l.recent[nObs - 1].value !== null) fc[nObs - 1] = lastObs.value;
  l.forecast.forEach((f, i) => { fc[nObs + i] = f.value; lo[nObs + i] = f.low; hi[nObs + i] = f.high; });
  const s1 = css("--series-1"), muted = css("--text-muted");
  const datasets = [
    { label: "80 % range", data: lo, borderWidth: 0, pointRadius: 0, fill: false, noTooltip: true },
    { label: "80 % range (high)", data: hi, borderWidth: 0, pointRadius: 0, fill: "-1", backgroundColor: css("--band"), noTooltip: true },
    { label: "Measured", data: observed, borderColor: s1, borderWidth: 2, pointRadius: 0, pointHoverRadius: 5, spanGaps: false, tension: 0.2 },
    { label: "Forecast", data: fc, borderColor: s1, borderWidth: 2, borderDash: [6, 4], pointRadius: (c) => (c.dataIndex >= nObs ? 4 : 0), pointBackgroundColor: s1, tension: 0.2 },
  ];
  POLLUTANTS[p].lines.forEach((t) => datasets.push(refLine(t.v, t.label, muted, n)));
  const opts = baseOptions();
  opts.scales.x.ticks.callback = function (v) { const d = this.getLabelForValue(v); return d.slice(5); };
  opts.scales.y.title = { display: true, text: `${p} daily mean (${UNIT})`, color: muted };
  opts.scales.y.beginAtZero = true;
  opts.plugins.tooltip.callbacks = { label: (c) => `${c.dataset.label}: ${fmt(c.parsed.y)} ${UNIT}` };
  draw("station-chart", { type: "line", data: { labels, datasets }, options: opts });
  $("station-legend").innerHTML = legendHTML([
    { label: "Measured", color: s1, kind: "line" },
    { label: "Forecast", color: s1, kind: "dash" },
    { label: "80 % forecast range", color: css("--band") },
  ]) + POLLUTANTS[p].lines.map((t) => `<span class="key"><span class="swatch dash" style="border-color:${muted}"></span>${esc(t.label)} (${t.v})</span>`).join("");

  // Drivers of tomorrow's forecast (SHAP).
  const tm = l.forecast.find((f) => f.drivers);
  if (tm) {
    const drivers = tm.drivers.slice().sort((a, b) => b.effect_pct - a.effect_pct);
    const up = css("--div-up"), down = css("--div-down");
    const dopts = baseOptions({ indexAxis: "y", interaction: { mode: "nearest", axis: "y", intersect: false } });
    dopts.scales.x.title = { display: true, text: "Push on tomorrow's forecast (%)", color: muted };
    dopts.scales.x.ticks.callback = (v) => `${v > 0 ? "+" : ""}${v}%`;
    dopts.scales.y.grid = { display: false };
    dopts.plugins.tooltip.callbacks = { label: (c) => `${signed(c.parsed.x)} %` };
    draw("drivers-chart", {
      type: "bar",
      data: { labels: drivers.map((d) => d.feature), datasets: [{
        label: "Effect", data: drivers.map((d) => d.effect_pct),
        backgroundColor: drivers.map((d) => (d.effect_pct >= 0 ? up : down)),
        borderRadius: 4, borderSkipped: "start", barThickness: 14,
      }] },
      options: dopts,
    });
    const b = band(p, tm.value);
    $("drivers-sub").innerHTML = `Tomorrow (${tm.date}): <strong>${fmt(tm.value)} ${UNIT}</strong> (80 % range ${fmt(tm.low)}–${fmt(tm.high)}) · ${statusHTML(b)}. Red bars push the forecast up, blue bars push it down.`;
  } else {
    $("drivers-sub").textContent = "No forecast explanation available.";
  }
  const rows = l.recent.slice(-14).map((r) => [r.date, fmt(r.value), "", "", ""])
    .concat(l.forecast.map((f) => [f.date, "", fmt(f.value), fmt(f.low), fmt(f.high)]));
  $("station-table").innerHTML = tableHTML(["Date", "Measured", "Forecast", "80 % low", "80 % high"], rows);
}

// ---------- section: limits ----------
function renderLimits() {
  const p = state.pollutant, a = state.data.annual;
  if (!a || !a.pollutants[p]) return;
  const limits = a.limits[p], ap = a.pollutants[p];
  const years = Object.values(ap.stations).flatMap((s) => Object.keys(s).map(Number));
  const year = Math.max(...years);
  const names = Object.fromEntries(state.data.stations.map((s) => [s.station, s.name]));
  const rows = Object.entries(ap.stations).filter(([, s]) => s[year] !== undefined)
    .map(([code, s]) => ({ code, name: names[code] || code, value: s[year] }))
    .sort((x, y) => y.value - x.value);
  const statusOf = (v) => (v <= limits.who_2021 ? { status: "good", text: "Within WHO guideline" }
    : v <= limits.eu_2030 ? { status: "warning", text: "Above WHO, within 2030 EU limit" }
    : v <= limits.eu_now ? { status: "serious", text: "Above 2030 EU limit" }
    : { status: "critical", text: "Above current EU limit" });
  $("limits-title").textContent = `${p}: annual mean by station, ${year}`;
  const muted = css("--text-muted");
  const n = rows.length;
  const vline = (x, label) => ({ type: "line", label, data: [{ x, y: -0.5 }, { x, y: n - 0.5 }], borderColor: muted,
    borderWidth: 1, borderDash: [4, 4], pointRadius: 0, noTooltip: true, showLine: true });
  const opts = baseOptions({ interaction: { mode: "nearest", intersect: false, axis: "y" } });
  opts.scales.y = { type: "linear", min: -0.5, max: n - 0.5, reverse: true, grid: { display: false }, border: { display: false },
    // One tick per station at integer positions (the axis range starts at -0.5, so default ticks miss them).
    afterBuildTicks: (axis) => { axis.ticks = rows.map((_, i) => ({ value: i })); },
    ticks: { autoSkip: false, color: muted, callback: (v) => (rows[v] ? rows[v].name : "") } };
  opts.scales.x = { type: "linear", beginAtZero: true, grid: { color: css("--grid") }, border: { color: css("--axis") },
    ticks: { color: muted }, title: { display: true, text: `Annual mean (${UNIT})`, color: muted } };
  opts.plugins.tooltip.callbacks = { title: (c) => (rows[c[0].parsed.y] || {}).name || "", label: (c) => `${fmt(c.parsed.x)} ${UNIT}` };
  draw("limits-chart", {
    type: "scatter",
    data: { datasets: [
      { label: "Stations", data: rows.map((r, i) => ({ x: r.value, y: i })), pointRadius: 6, pointHoverRadius: 8,
        backgroundColor: rows.map((r) => statusColor(statusOf(r.value).status)), borderColor: css("--surface-1"), borderWidth: 2 },
      vline(limits.who_2021, "WHO"), vline(limits.eu_2030, "EU 2030"), vline(limits.eu_now, "EU now"),
    ] },
    options: opts,
  });
  const over = rows.filter((r) => r.value > limits.eu_2030).length;
  $("limits-legend").innerHTML = ["good", "warning", "serious", "critical"].map((s) => {
    const sample = { good: limits.who_2021, warning: limits.eu_2030, serious: limits.eu_now, critical: Infinity }[s];
    return `<span class="key">${statusHTML(statusOf(sample === Infinity ? limits.eu_now + 1 : sample))}</span>`;
  }).join("") + `<span class="key"><span class="swatch dash" style="border-color:${muted}"></span>Reference lines: WHO ${limits.who_2021} · EU 2030 ${limits.eu_2030} · EU now ${limits.eu_now}</span>`
    + `<span class="key"><strong>${over} of ${n}</strong>&nbsp;stations above the 2030 limit</span>`;
  $("limits-table").innerHTML = tableHTML(["Station", `${year} mean (${UNIT})`, "Status"],
    rows.map((r) => [esc(r.name), fmt(r.value), statusHTML(statusOf(r.value))]));

  // National trend.
  const tr = state.data.crisis && state.data.crisis.trends && state.data.crisis.trends[p];
  const s1 = css("--series-1"), s2 = css("--series-2");
  let labels, datasets, tableRows;
  if (tr) {
    labels = Object.keys(tr);
    datasets = [
      { label: "Measured", data: labels.map((y) => tr[y].value), borderColor: s1, backgroundColor: s1, borderWidth: 2, pointRadius: 3 },
      { label: "Weather-normalised", data: labels.map((y) => tr[y].normalised), borderColor: s2, backgroundColor: s2, borderWidth: 2, pointRadius: 3 },
    ];
    tableRows = labels.map((y) => [y, fmt(tr[y].value), fmt(tr[y].normalised)]);
    $("trend-title").textContent = `${p}: national trend, measured vs weather-normalised`;
    $("trend-legend").innerHTML = legendHTML([{ label: "Measured (station average)", color: s1, kind: "line" }, { label: "Weather-normalised", color: s2, kind: "line" }]);
  } else {
    labels = Object.keys(ap.national);
    datasets = [{ label: "Measured", data: labels.map((y) => ap.national[y].mean), borderColor: s1, backgroundColor: s1, borderWidth: 2, pointRadius: 3 }];
    tableRows = labels.map((y) => [y, fmt(ap.national[y].mean), ""]);
    $("trend-title").textContent = `${p}: national trend (measured)`;
    $("trend-legend").innerHTML = `<span>Weather-normalised trend is computed for PM10 and NO2.</span>`;
  }
  const opts2 = baseOptions();
  opts2.scales.y.beginAtZero = true;
  opts2.scales.y.title = { display: true, text: `Annual mean (${UNIT})`, color: css("--text-muted") };
  opts2.plugins.tooltip.callbacks = { label: (c) => `${c.dataset.label}: ${fmt(c.parsed.y)} ${UNIT}` };
  draw("trend-chart", { type: "line", data: { labels, datasets }, options: opts2 });
  $("trend-table").innerHTML = tableHTML(["Year", "Measured", "Weather-normalised"], tableRows);
}

// ---------- section: crisis ----------
function excessChart(id, legendId, tableId, rows, placebo, valueLabel) {
  const highlight = css("--series-2"), neutral = css("--series-neutral"), muted = css("--text-muted");
  const labels = rows.map((r) => seasonLabel(r.season));
  const values = rows.map((r) => pct(r.log_ratio));
  const n = labels.length;
  const datasets = [{
    type: "bar", label: valueLabel, data: values, borderRadius: 4, borderSkipped: "start", maxBarThickness: 36,
    backgroundColor: rows.map((r) => (r.season === 2022 ? highlight : neutral)),
  }];
  if (placebo && placebo.placebo_sd !== undefined) {
    const lo = pct(placebo.placebo_mean - 2 * placebo.placebo_sd), hi = pct(placebo.placebo_mean + 2 * placebo.placebo_sd);
    datasets.push(refLine(lo, "Expected range (low)", muted, n), refLine(hi, "Expected range (high)", muted, n));
    datasets.forEach((d) => { if (d.borderDash) d.type = "line"; });
  }
  const opts = baseOptions({ interaction: { mode: "index", intersect: false } });
  opts.scales.y.title = { display: true, text: "Measured vs expected (%)", color: muted };
  opts.scales.y.ticks.callback = (v) => `${v > 0 ? "+" : ""}${v}%`;
  opts.scales.x.grid = { display: false };
  opts.plugins.tooltip.callbacks = { label: (c) => `${c.dataset.label}: ${signed(c.parsed.y)} %` };
  draw(id, { type: "bar", data: { labels, datasets }, options: opts });
  $(legendId).innerHTML = legendHTML([
    { label: "Crisis winter 2022/23", color: highlight }, { label: "Other winters", color: neutral },
  ]) + (placebo && placebo.placebo_sd !== undefined
    ? `<span class="key"><span class="swatch dash" style="border-color:${muted}"></span>Range expected by chance (earlier winters, ±2 SD)</span>` : "");
  $(tableId).innerHTML = tableHTML(["Winter", valueLabel + " (%)", ...(rows[0].observed !== undefined ? ["Measured", "Expected", "Stations"] : [])],
    rows.map((r) => [seasonLabel(r.season), signed(pct(r.log_ratio)),
      ...(r.observed !== undefined ? [fmt(r.observed), fmt(r.predicted), r.stations] : [])]));
}

function describe(test) {
  if (!test || test.z === undefined) return null;
  const inRange = Math.abs(test.z) < 2;
  return { inRange, diff: test.crisis_minus_placebo_pct, z: test.z };
}

function renderCrisis() {
  const c = state.data.crisis;
  if (!c) { $("crisis-verdict").textContent = "Results not available yet."; return; }
  const hu = describe(c.hu_pm10 && c.hu_pm10.placebo_test);
  const did = describe(c.did && c.did.placebo_test);
  const main = did || hu;
  if (main) {
    const what = did ? "Compared with Austria, Czechia and Slovakia" : "In Hungary";
    const verdict = main.inRange
      ? `No clear crisis effect. ${what}, winter 2022/23 PM10 was ${signed(main.diff)} % relative to what earlier winters would lead us to expect, within the range of ordinary year-to-year variation (z = ${signed(main.z)}).`
      : `${what}, winter 2022/23 PM10 was ${signed(main.diff)} % relative to expectation, outside the range of ordinary year-to-year variation (z = ${signed(main.z)}).`;
    $("crisis-verdict").innerHTML = `<strong>Result</strong>${esc(verdict)}`;
  }
  excessChart("excess-chart", "excess-legend", "excess-table", c.hu_pm10.by_season, c.hu_pm10.placebo_test, "Measured vs expected");
  if (c.did) {
    excessChart("did-chart", "did-legend", "did-table", c.did.hu_minus_neighbours, c.did.placebo_test, "Hungary minus neighbours");
  } else {
    $("did-legend").textContent = "Comparison with neighbouring countries: weather data still being downloaded.";
  }

  const checks = [];
  const no2 = describe(c.hu_no2 && c.hu_no2.placebo_test);
  if (no2) {
    const dir = no2.z < 0 ? "fell" : "rose";
    const note = Math.abs(no2.z) >= 2
      ? `NO<sub>2</sub> comes mostly from traffic and gas burning, not wood, yet it ${dir} beyond the usual range that winter, so something other than wood heating changed too (for example traffic or gas use). That is why the comparisons below matter.`
      : Math.abs(no2.z) >= 1.5
        ? `NO<sub>2</sub> comes mostly from traffic and gas burning, not wood. It ${dir} to the edge of the usual range that winter, so something other than wood heating may have changed too (for example traffic or gas use). That is why the comparisons below matter.`
        : `NO<sub>2</sub> comes mostly from traffic and gas burning, not wood, and it stayed within the usual range, as expected.`;
    checks.push(`<p class="check"><span class="tag">Negative control (NO<sub>2</sub>):</span> ${signed(no2.diff)} % vs expectation in 2022/23 (z = ${signed(no2.z)}). ${note}</p>`);
  }
  const wc = c.within_hu_contrast || {};
  const pmC = describe(wc.PM10 && wc.PM10.placebo_test), noC = describe(wc.NO2 && wc.NO2.placebo_test);
  if (pmC && noC) checks.push(`<p class="check"><span class="tag">Suburban/rural vs urban stations:</span> wood heating is more common outside city centres, so a real effect should hit suburban and rural stations harder. In 2022/23 they did fare worse than urban ones for PM10 (${signed(pmC.diff)} % beyond the usual gap, z = ${signed(pmC.z)}), but just as much for traffic NO<sub>2</sub> (${signed(noC.diff)} %, z = ${signed(noC.z)}).</p>`);
  const tri = describe(c.triple_difference && c.triple_difference.placebo_test);
  if (tri) checks.push(`<p class="check"><span class="tag">Wood-smoke-specific part (triple difference):</span> the PM10 contrast minus the NO<sub>2</sub> contrast is ${signed(tri.diff)} % in 2022/23 (z = ${signed(tri.z)}). The rural–urban shift was shared with traffic NO<sub>2</sub>, so it points to changes in urban activity rather than more wood burning.</p>`);
  if (hu) checks.push(`<p class="check"><span class="tag">Placebo test, Hungary alone:</span> 2022/23 differs from earlier winters by ${signed(hu.diff)} % (z = ${signed(hu.z)}; |z| ≥ 2 would be unusual).</p>`);
  const hc = state.data.health && state.data.health.crisis;
  if (hc) {
    const r = (k) => Math.round(hc[k].deaths);
    checks.push(`<p class="check"><span class="tag">In health terms:</span> the crisis-winter estimate corresponds to ${signed(hc.central.winter_pm10_change)} ${UNIT} winter PM10, or ${signed(r("central"), 0)} deaths over a year (95 % range ${signed(r("low"), 0)} to ${signed(r("high"), 0)}), using the health-impact method below.</p>`);
  }
  $("checks").innerHTML = checks.join("") || "<p>Not available yet.</p>";

  // COVID validation.
  const cv = (c.covid_no2 || []).filter((r) => r.stations === "all");
  if (cv.length) {
    const highlight = css("--series-2"), neutral = css("--series-neutral"), muted = css("--text-muted");
    const opts = baseOptions();
    opts.scales.y.ticks.callback = (v) => `${v > 0 ? "+" : ""}${v}%`;
    opts.scales.y.title = { display: true, text: "Measured vs expected (%)", color: muted };
    opts.scales.x.grid = { display: false };
    opts.plugins.tooltip.callbacks = { label: (ctx) => `${signed(ctx.parsed.y)} %` };
    draw("covid-chart", { type: "bar", data: { labels: cv.map((r) => r.year), datasets: [{ label: "NO2, all stations",
      data: cv.map((r) => r.excess_pct), backgroundColor: cv.map((r) => (r.year === 2020 ? highlight : neutral)),
      borderRadius: 4, borderSkipped: "start", maxBarThickness: 36 }] }, options: opts });
    $("covid-legend").innerHTML = legendHTML([{ label: "2020 lockdown", color: highlight }, { label: "Same weeks, other years", color: neutral }]);
    $("covid-table").innerHTML = tableHTML(["Year", "Stations", "Measured", "Expected", "Difference (%)"],
      c.covid_no2.map((r) => [r.year, r.stations, fmt(r.observed), fmt(r.predicted), signed(r.excess_pct)]));
  }
}

// ---------- section: health ----------
function renderHealth() {
  const h = state.data.health;
  if (!h) return;
  const years = Object.keys(h.yearly);
  const last = h.yearly[h.latest_year];
  const avoided = last.attr - last.attr_eu2030;
  const tiles = [
    { label: `Attributable deaths, ${h.latest_year}`, value: Math.round(last.attr).toLocaleString("en-GB"),
      note: `95 % range ${Math.round(last.low).toLocaleString("en-GB")}–${Math.round(last.high).toLocaleString("en-GB")} · age 30+` },
    { label: "Population-weighted PM2.5", value: `${fmt(last.pop_weighted_pm25)} ${UNIT}`, note: `WHO guideline 5 · EU 2030 limit 10` },
    { label: "Avoidable at the 2030 EU limit", value: `≈ ${Math.round(avoided).toLocaleString("en-GB")}`, note: "deaths per year, if no county exceeded 10 µg/m³" },
  ];
  $("health-tiles").innerHTML = tiles.map((t) =>
    `<div class="tile"><div class="label">${esc(t.label)}</div><div class="value">${esc(t.value)}</div><div class="note">${esc(t.note)}</div></div>`).join("");

  const s1 = css("--series-1"), muted = css("--text-muted");
  const opts = baseOptions();
  opts.scales.y.beginAtZero = true;
  opts.scales.y.title = { display: true, text: "Deaths per year", color: muted };
  opts.scales.x.grid = { display: false };
  opts.plugins.tooltip.callbacks = {
    label: (c) => { const r = h.yearly[years[c.dataIndex]]; return `${Math.round(r.attr).toLocaleString("en-GB")} (95 % range ${Math.round(r.low).toLocaleString("en-GB")}–${Math.round(r.high).toLocaleString("en-GB")})`; },
  };
  draw("health-chart", { type: "bar", data: { labels: years, datasets: [{ label: "Attributable deaths",
    data: years.map((y) => h.yearly[y].attr), backgroundColor: s1, borderRadius: 4, borderSkipped: "start", maxBarThickness: 36 }] }, options: opts });
  $("health-legend").innerHTML = "";
  $("health-table").innerHTML = tableHTML(["Year", "Deaths age 30+", "Attributable", "95 % low", "95 % high", "Pop.-weighted PM2.5"],
    years.map((y) => { const r = h.yearly[y]; return [y, Math.round(r.deaths).toLocaleString("en-GB"), Math.round(r.attr).toLocaleString("en-GB"),
      Math.round(r.low).toLocaleString("en-GB"), Math.round(r.high).toLocaleString("en-GB"), fmt(r.pop_weighted_pm25)]; }));
  $("county-title").textContent = `By county, ${h.latest_year}`;
  $("county-table").innerHTML = tableHTML(["County", `PM2.5`, "Deaths", "Per 100k (30+)"],
    h.counties.map((r) => [`${esc(r.county)}<div class="cell-note">${esc(r.method)}</div>`, fmt(r.pm25),
      Math.round(r.attr_central).toLocaleString("en-GB"), r.pop30 ? fmt(1e5 * r.attr_central / r.pop30, 0) : "–"]))
    + `<p class="sub" style="margin-top:8px">PM2.5 in ${UNIT}, annual mean. "PM10 × ratio": no PM2.5 monitor in the county, so PM10 was converted with the measured PM2.5/PM10 ratio. "National background mean": no background monitor in the county.</p>`;
}

// ---------- section: skill ----------
function renderSkill() {
  const e = state.data.evalr;
  if (e) {
    const rows = Object.entries(e).map(([p, r]) => {
      const s = r.scores, wm = r.warnings.model[0], wp = r.warnings.persistence[0];
      return [p, fmt(s.model.mae), fmt(s.persistence.mae), fmt(s.climatology.mae),
        `${signed(100 * s.model.skill_vs_persistence, 0)} %`, `${fmt(wm.csi, 2)} vs ${fmt(wp.csi, 2)} (> ${wm.threshold})`];
    });
    $("skill-table").innerHTML = tableHTML(["Pollutant", "Model", "Persistence", "Climatology", "Improvement on persistence", "Warning CSI: model vs persistence"], rows)
      + `<p class="sub" style="margin-top:8px">Lower error is better. CSI (critical success index) scores days above the threshold as warnings: hits / (hits + misses + false alarms).</p>`;
  }
  const sh = state.data.shap && state.data.shap[state.pollutant];
  if (!sh) return;
  const entries = Object.entries(sh.mean_abs_shap).slice(0, 12);
  const s1 = css("--series-1"), muted = css("--text-muted");
  const opts = baseOptions({ indexAxis: "y", interaction: { mode: "nearest", axis: "y", intersect: false } });
  opts.scales.y.grid = { display: false };
  opts.scales.x.title = { display: true, text: "Average influence on the forecast (%)", color: muted };
  opts.plugins.tooltip.callbacks = { label: (c) => `±${fmt(c.parsed.x)} %` };
  $("shap-title").textContent = `What the ${state.pollutant} model relies on most`;
  draw("shap-chart", { type: "bar", data: { labels: entries.map(([f]) => FEATURE_LABELS[f] || f), datasets: [{
    label: "Mean |SHAP|", data: entries.map(([, v]) => pct(v)), backgroundColor: s1, borderRadius: 4, borderSkipped: "start", barThickness: 14 }] },
    options: opts });
  $("shap-table").innerHTML = tableHTML(["Input", "Average influence (%)"], entries.map(([f, v]) => [esc(FEATURE_LABELS[f] || f), fmt(pct(v))]));
}

// ---------- wiring ----------
function renderAll() {
  renderTiles();
  renderMap();
  renderStation();
  renderLimits();
  renderCrisis();
  renderHealth();
  renderSkill();
}

function pickDefaultStation() {
  const order = ["HU0042A", "HU0056A", "HU0036A", "HU0041A"];
  for (const code of order) if (stationLive(code)) return code;
  const any = state.data.stations.find((s) => stationLive(s.station));
  return any ? any.station : state.data.stations[0].station;
}

async function init() {
  Chart.defaults.font.family = 'system-ui, -apple-system, "Segoe UI", sans-serif';
  Chart.defaults.font.size = 12;
  const files = { stations: "data/stations.json", live: "data/live.json", annual: "data/annual.json",
                  crisis: "data/crisis.json", evalr: "data/forecast_eval.json", health: "data/health.json" };
  const results = await Promise.allSettled(Object.values(files).map(getJSON));
  Object.keys(files).forEach((k, i) => { if (results[i].status === "fulfilled") state.data[k] = results[i].value; });
  state.data.stations = (state.data.stations || { stations: [] }).stations;
  state.data.shap = {};
  await Promise.allSettled(Object.keys(POLLUTANTS).map(async (p) => { state.data.shap[p] = await getJSON(`data/shap_${p}.json`); }));

  const live = state.data.live;
  $("updated").textContent = live
    ? `Forecast updated ${new Date(live.generated_at).toLocaleString("en-GB", { dateStyle: "medium", timeStyle: "short" })}. Measurements are provisional until verified by the EEA.`
    : "Live data not available.";
  state.station = pickDefaultStation();

  document.querySelectorAll(".pill").forEach((b) => b.addEventListener("click", () => {
    state.pollutant = b.dataset.pollutant;
    document.querySelectorAll(".pill").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    renderTiles(); renderMap(); renderStation(); renderLimits(); renderSkill();
  }));
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", renderAll);
  renderAll();
}

init();
