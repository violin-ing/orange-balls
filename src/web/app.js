/*
  Readiness front end: the International View and the Bilateral View.

  International View: every country coloured by its readiness band (1 = most
  difficult conditions, 5 = best placed), with its criteria and the reasons
  it sits where it does.

  Bilateral View: click a country and the map shows every other country from
  that country's point of view, coloured by how cooperative or conflictual
  their recent contact has been (relation band 1 = most conflictual,
  5 = most cooperative). Countries with too little contact to judge are
  hatched, never coloured as good relations (decision log 25.3).

  Data comes from python -m src.export_web (see index.html for how to serve
  it). Colours always come with words: the legend, the tooltip and the panels
  say what each colour means (decision log 21.6).

  Hover and pin: no country is chosen at the start. Moving the cursor over a
  country shows it (in the International View it is outlined and the rest
  fade; in the Bilateral View the map is redrawn from its point of view), and
  a card on the map sums it up, so it is obvious that every country can be
  explored. Clicking a country pins it: the view stays on it while the
  cursor moves. Clicking it again, or the sea, unpins it (hover mode).

  International View: clicking another country pins that one instead.

  Bilateral View, with a country pinned: clicking another country keeps the
  point of view and opens that pair below the map, saying why it has its
  colour (what the events were, who started them, the trend, and where its
  score sits). Clicking that country again makes it the point of view (the
  map is redrawn from its side); a button below closes the pair.
*/
(function () {
  const INK = '#1b2230';
  const DATA = '../../data/web/';
  const MAX_ZOOM = 120;

  const BAND_COLOURS = {
    1: { bg: '#9c3a12', fg: '#ffffff' }, 2: { bg: '#e07b39', fg: INK },
    3: { bg: '#f3dcae', fg: INK }, 4: { bg: '#9cc3e0', fg: INK },
    5: { bg: '#2c6694', fg: '#ffffff' }
  };
  const RELATION_COLOURS = {
    1: { bg: '#b2182b', fg: '#ffffff' }, 2: { bg: '#ef8a62', fg: INK },
    3: { bg: '#f2e6c4', fg: INK }, 4: { bg: '#a6d96a', fg: INK },
    5: { bg: '#1a9641', fg: '#ffffff' }
  };
  const HATCH = 'url(#nodata-hatch)';
  const HATCH_CSS = 'repeating-linear-gradient(45deg, #e3e5e8 0 5px, #bfc5cc 5px 7px)';

  // Full names in place of the map data's abbreviations
  const FIX = {
    'eSwatini': 'Eswatini', 'Macedonia': 'North Macedonia', 'Turkey': 'Türkiye',
    'United States of America': 'United States', 'S. Sudan': 'South Sudan',
    'Dem. Rep. Congo': 'DR Congo', 'Central African Rep.': 'Central African Republic',
    'Dominican Rep.': 'Dominican Republic', 'Eq. Guinea': 'Equatorial Guinea',
    'Bosnia and Herz.': 'Bosnia and Herzegovina', 'Solomon Is.': 'Solomon Islands',
    'Marshall Is.': 'Marshall Islands', 'Antigua and Barb.': 'Antigua and Barbuda',
    'St. Vin. and Gren.': 'Saint Vincent and the Grenadines', 'St. Kitts and Nevis': 'Saint Kitts and Nevis',
    'W. Sahara': 'Western Sahara', 'N. Cyprus': 'Northern Cyprus', 'Fr. Polynesia': 'French Polynesia',
    'Fr. S. Antarctic Lands': 'French Southern Territories', 'N. Mariana Is.': 'Northern Mariana Islands',
    'U.S. Virgin Is.': 'US Virgin Islands', 'British Virgin Is.': 'British Virgin Islands',
    'S. Geo. and the Is.': 'South Georgia and the South Sandwich Islands',
    'Br. Indian Ocean Ter.': 'British Indian Ocean Territory', 'Indian Ocean Ter.': 'Australian Indian Ocean Territories',
    'Pitcairn Is.': 'Pitcairn Islands', 'Falkland Is.': 'Falkland Islands', 'Cayman Is.': 'Cayman Islands',
    'Turks and Caicos Is.': 'Turks and Caicos Islands', 'Cook Is.': 'Cook Islands',
    'St. Pierre and Miquelon': 'Saint Pierre and Miquelon', 'Wallis and Futuna Is.': 'Wallis and Futuna',
    'Faeroe Is.': 'Faroe Islands', 'Heard I. and McDonald Is.': 'Heard Island and McDonald Islands',
    'Ashmore and Cartier Is.': 'Ashmore and Cartier Islands'
  };

  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  const pct = (x) => (Math.max(0, Math.min(1, x)) * 100).toFixed(1) + '%';
  const items = (list) => '<ul class="items">' + list.map((x) => '<li>' + esc(x) + '</li>').join('') + '</ul>';
  const longDate = (iso) => new Date(iso + 'T00:00:00Z').toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric', timeZone: 'UTC' });

  async function getJSON(url) {
    const response = await fetch(url, { cache: 'no-store' });
    if (!response.ok) throw new Error(url + ': ' + response.status);
    return response.json();
  }

  // ---- State ----
  // sel = the country shown (null at the start); pinned = the country
  // clicked, or null in hover mode; other = in the Bilateral View, the
  // second country of the pair being explained
  const state = { view: 'international', date: null, sel: null, pinned: null, other: null, intl: null, bil: null };
  let view = { x: 0, y: 0, w: 960 };
  let drag = null, wasDrag = false;
  let W = 960, H = 470;
  let names = {}, keys = [], biggest = {}, pathsByKey = {};

  const mapEl = $('map'), svg = $('world'), group = $('countries'), tooltip = $('tooltip');
  const mapCard = document.createElement('div');
  mapCard.className = 'map-card';
  mapCard.id = 'map-card';
  mapEl.appendChild(mapCard);

  // ---- Map: draw every country once ----
  function buildMap(geo) {
    W = geo.w; H = geo.h; view = { x: 0, y: 0, w: W };
    const SVGNS = 'http://www.w3.org/2000/svg';
    for (const f of geo.countries) {
      const key = f.iso || f.name;
      const name = FIX[f.name] || f.name;
      if (!names[key]) { names[key] = name; keys.push(key); }
      if (!biggest[key] || f.area > biggest[key].area) biggest[key] = f;
      const p = document.createElementNS(SVGNS, 'path');
      p.setAttribute('d', f.d);
      p.dataset.key = key;
      group.appendChild(p);
      (pathsByKey[key] = pathsByKey[key] || []).push(p);
    }
    keys.sort((a, b) => names[a].localeCompare(names[b]));
    $('find-country').innerHTML = '<option value="">Choose a country</option>' + keys.map((k) => '<option value="' + esc(k) + '">' + esc(names[k]) + '</option>').join('');
  }

  // ---- What each country looks like in the current view ----
  function international(key) {
    return state.intl && state.intl.countries[key];
  }

  function partners(key = state.sel) {
    return (state.bil && state.bil.partners[key]) || {};
  }

  // A partner field by name (bilateral.json "fields"), so files exported
  // with fewer fields still work: a missing field is undefined
  function fld(p, name) {
    const i = state.bil ? state.bil.fields.indexOf(name) : -1;
    return i < 0 ? undefined : p[i];
  }

  function relationBand(band) {
    return state.bil ? state.bil.bands.find((b) => b.band === band) : null;
  }

  function fillFor(key) {
    if (state.view === 'international') {
      const c = international(key);
      return c ? BAND_COLOURS[c.band].bg : HATCH;
    }
    if (!state.sel) return '#d5dbe2';
    if (key === state.sel) return INK;
    const p = partners()[key];
    return p && p[0] > 0 ? RELATION_COLOURS[p[0]].bg : HATCH;
  }

  function tipFor(key) {
    const name = esc(names[key] || key);
    if (state.view === 'international') {
      const c = international(key);
      if (!c) return name + ': not scored on this date';
      const band = state.intl.bands.find((b) => b.band === c.band);
      return name + ': band ' + c.band + ', ' + esc(band.label) + ' (score ' + c.score.toFixed(2) + ')';
    }
    if (!state.sel || key === state.sel) {
      return name + (state.pinned === key ? ' (pinned)' : '') + '<br>Click to ' + (state.pinned === key ? 'unpin' : 'pin');
    }
    const p = partners()[key];
    const days = state.bil ? state.bil.window_days : 90;
    const hint = !state.pinned ? '' : '<br><em>' + (key === state.other ? 'Click again to see the map from its side' : 'Click to see why') + '</em>';
    if (!p) return name + ': no recorded contact with ' + esc(names[state.sel]) + ' in ' + days + ' days' + hint;
    const label = relationBand(p[0]).label;
    const share = p[2] ? Math.round(100 * p[3] / p[2]) : 0;
    const trend = trendText(p);
    return name + ': ' + esc(label) + (trend ? ', ' + trend : '') + '<br>' + p[2] + ' events in ' + days + ' days, ' +
      share + '% conflictual' + hint;
  }

  // Trend (decision log 31.2): the last 30 days against the 60 before.
  // Files exported before it was added have none.
  function trendText(p) {
    const t = fld(p, 'trend');
    if (t === 1) return '↑ improving';
    if (t === -1) return '↓ worsening';
    return '';
  }

  function recolour() {
    for (const key of keys) {
      const fill = fillFor(key);
      for (const p of pathsByKey[key]) p.setAttribute('fill', fill);
    }
  }

  // ---- Zoom, pan and labels ----
  function applyView() {
    const vh = view.w * H / W;
    svg.setAttribute('viewBox', [view.x, view.y, view.w, vh].map((v) => v.toFixed(3)).join(' '));
    const zoom = W / view.w;
    $('nodata-hatch').setAttribute('patternTransform', 'rotate(45) scale(' + (1 / Math.sqrt(zoom)).toFixed(4) + ')');
    $('zoom-label').textContent = zoom.toFixed(1) + '× zoom';
    drawLabels();
  }

  // Country names appear once zoomed in, for countries wide enough on screen
  function drawLabels() {
    const zoom = W / view.w, vh = view.w * H / W;
    const ppu = (mapEl.clientWidth || 900) / view.w;
    let html = '';
    if (zoom >= 1.2) {
      for (const key of keys) {
        const f = biggest[key], name = names[key];
        const need = Math.min(name.length * 6.5, 56);
        const fits = f.bw * ppu >= need || (f.bh * ppu >= need * 1.3 && f.bw * ppu >= 14);
        const inView = f.lx > view.x && f.lx < view.x + view.w && f.ly > view.y && f.ly < view.y + vh;
        if (!inView || !(fits || key === state.sel)) continue;
        html += '<span class="' + (key === state.sel ? 'sel' : '') + '" style="left:' +
          ((f.lx - view.x) / view.w * 100).toFixed(3) + '%;top:' + ((f.ly - view.y) / vh * 100).toFixed(3) + '%">' + esc(name) + '</span>';
      }
    }
    $('labels').innerHTML = html;
  }

  function setView(x, y, w) {
    w = Math.max(W / MAX_ZOOM, Math.min(W, w));
    const h = w * H / W;
    view = { w, x: Math.max(0, Math.min(W - w, x)), y: Math.max(0, Math.min(H - h, y)) };
    applyView();
  }

  function zoomAt(fx, fy, factor) {
    const vh = view.w * H / W;
    const px = view.x + fx * view.w, py = view.y + fy * vh;
    const nw = Math.max(W / MAX_ZOOM, Math.min(W, view.w / factor));
    setView(px - fx * nw, py - fy * (nw * H / W), nw);
  }

  mapEl.addEventListener('wheel', (e) => {
    e.preventDefault();
    const r = mapEl.getBoundingClientRect();
    zoomAt((e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height, e.deltaY < 0 ? 1.35 : 1 / 1.35);
  }, { passive: false });

  svg.addEventListener('pointerdown', (e) => {
    drag = { x: e.clientX, y: e.clientY, vx: view.x, vy: view.y, moved: false };
    wasDrag = false;
  });
  svg.addEventListener('pointermove', (e) => {
    const p = e.target.closest('path[data-key]');
    const r = mapEl.getBoundingClientRect();
    if (p && !(drag && drag.moved)) {
      // hover mode: show the country under the cursor
      if (!state.pinned && p.dataset.key !== state.sel) show(p.dataset.key);  // hover mode
      tooltip.innerHTML = tipFor(p.dataset.key);
      tooltip.classList.remove('hidden');
      const x = e.clientX - r.left + 14, y = e.clientY - r.top + 14;
      tooltip.style.left = Math.min(x, r.width - 270) + 'px';
      tooltip.style.top = Math.min(y, r.height - 60) + 'px';
    } else {
      tooltip.classList.add('hidden');
    }
    if (!drag) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    if (Math.abs(dx) + Math.abs(dy) > 4) { drag.moved = true; svg.classList.add('dragging'); }
    if (!drag.moved) return;
    setView(drag.vx - dx * view.w / r.width, drag.vy - dy * view.w / r.width, view.w);
  });
  const endDrag = () => { wasDrag = !!(drag && drag.moved); drag = null; svg.classList.remove('dragging'); };
  svg.addEventListener('pointerup', endDrag);
  svg.addEventListener('pointerleave', () => { drag = null; svg.classList.remove('dragging'); tooltip.classList.add('hidden'); });
  svg.addEventListener('click', (e) => {
    if (wasDrag) { wasDrag = false; return; }
    const p = e.target.closest('path[data-key]');
    if (!p) { unpin(); return; }  // a click on the sea unpins
    const key = p.dataset.key;
    if (key === state.pinned) unpin();
    else if (state.view === 'bilateral' && state.pinned && key === state.other) pin(key);  // its point of view
    else if (state.view === 'bilateral' && state.pinned) explain(key);
    else pin(key);
    tooltip.innerHTML = tipFor(key);
  });

  $('zoom-in').addEventListener('click', () => zoomAt(0.5, 0.5, 1.5));
  $('zoom-out').addEventListener('click', () => zoomAt(0.5, 0.5, 1 / 1.5));
  $('zoom-reset').addEventListener('click', () => setView(0, 0, W));
  window.addEventListener('resize', drawLabels);
  $('find-country').addEventListener('change', (e) => { if (e.target.value) pin(e.target.value); else unpin(); });

  // ---- Legend and distribution ----
  function drawLegend() {
    let html = '', counts = [];
    if (state.view === 'international') {
      const bands = state.intl ? state.intl.bands : [];
      html = bands.map((b) => '<div><span class="sw" style="background:' + BAND_COLOURS[b.band].bg + '"></span><span><strong>Band ' +
        b.band + '</strong> <span class="muted">' + esc(b.label) + '</span></span></div>').join('') +
        '<div><span class="sw hatch"></span><span class="muted">Not scored</span></div>';
      const scored = state.intl ? Object.values(state.intl.countries) : [];
      counts = [1, 2, 3, 4, 5].map((b) => [b, scored.filter((c) => c.band === b).length]);
      counts.push([0, keys.length - scored.length]);
      $('dist-label').textContent = 'Countries per band on this date';
    } else {
      const bands = state.bil ? state.bil.bands.filter((b) => b.band > 0) : [];
      html = '<div><span class="sw" style="background:' + INK + '"></span><span class="muted">Selected country</span></div>' +
        bands.map((b) => '<div><span class="sw" style="background:' + RELATION_COLOURS[b.band].bg + '"></span><span><strong>' +
          esc(b.label) + '</strong></span></div>').join('') +
        '<div><span class="sw hatch"></span><span class="muted">Too little contact to judge</span></div>';
      const list = Object.values(partners());
      counts = [1, 2, 3, 4, 5].map((b) => [b, list.filter((p) => p[0] === b).length]);
      counts.push([0, list.filter((p) => p[0] === 0).length]);
      $('dist-label').textContent = 'Countries with contact, by relation band';
    }
    $('legend').innerHTML = html;
    const colours = state.view === 'international' ? BAND_COLOURS : RELATION_COLOURS;
    $('dist').innerHTML = counts.filter(([, n]) => n > 0).map(([b, n]) => {
      const bg = b ? colours[b].bg : HATCH_CSS;
      const what = b ? (state.view === 'international' ? 'Band ' + b : relationBand(b).label) :
        (state.view === 'international' ? 'Not scored' : 'Too little contact');
      return '<div title="' + esc(what) + ': ' + n + '" style="flex:' + n + ' 1 0;background:' + bg +
        ';color:' + (b ? colours[b].fg : '#3d4654') + '">' + n + '</div>';
    }).join('');
  }

  // ---- International View panels ----
  function prompt(text) {
    $('detail').innerHTML = '<p class="note">' + text + '</p>';
  }

  function drawInternationalDetail() {
    if (!state.sel) return prompt('Hover over a country on the map to see its band and the reasons for it; click to pin it.');
    const key = state.sel, name = names[key] || key;
    const c = international(key);
    let html = '<div class="detail-head"><div><div class="iso">' + esc(key) + '</div><h2>' + esc(name) + '</h2></div>';
    if (!c) {
      const missing = state.intl && state.intl.partial[key];
      const byKey = {};
      if (state.intl) for (const cr of state.intl.criteria) byKey[cr.key] = cr.name;
      html += '<div class="badge" style="background:#e3e5e8;color:#3d4654;font-size:13px;font-weight:600">No band</div></div>' +
        '<p class="note">' + (missing
          ? 'Not scored: no data on this date for ' + esc(missing.map((m) => byKey[m] || m).join(', ')) + '.'
          : 'Not scored: no data on this date.') + '</p>';
      $('detail').innerHTML = html;
      return;
    }
    const band = state.intl.bands.find((b) => b.band === c.band);
    const colour = BAND_COLOURS[c.band];
    const cuts = state.intl.cuts, edges = [0].concat(cuts, [1]);
    const err = 1.96 * c.se;
    const criteria = {};
    for (const cr of state.intl.criteria) criteria[cr.key] = cr;

    html += '<div class="badge" style="background:' + colour.bg + ';color:' + colour.fg + '">Band ' + c.band + '</div></div>' +
      '<div><div class="band-name">' + esc(band.label) + '</div>' + items(band.actions) + '</div>';
    if (c.drivers.length) {
      html += '<div class="field"><span class="field-label">Main reasons</span><ul class="items">' +
        c.drivers.map((k) => '<li><strong>' + esc(criteria[k].label) + ':</strong> ' + esc(criteria[k].text) + '</li>').join('') +
        '</ul></div>';
    }
    html += '<div class="field"><div class="score-row"><span class="field-label">Score and band range</span>' +
      '<span style="font-size:13px"><strong>' + c.score.toFixed(2) + '</strong> <span style="color:#5b6472">± ' + err.toFixed(2) +
      (c.band_low === c.band_high ? ' · band ' + c.band_low + ' only' : ' · bands ' + c.band_low + '–' + c.band_high) +
      '</span></span></div><div class="track-wrap"><div class="track">' +
      [1, 2, 3, 4, 5].map((b) => '<div style="background:' + BAND_COLOURS[b].bg + ';width:' + pct(edges[b] - edges[b - 1]) + '"></div>').join('') +
      '</div><div class="whisker" style="left:' + pct(c.score - err) + ';width:' + pct(2 * err) + '"></div>' +
      '<div class="marker" style="left:' + pct(c.score) + '"></div></div></div>' +
      '<div class="criteria"><span class="field-label">Criteria (0 to 1, 1 = best)</span>' +
      state.intl.groups.map((g) => {
        const rows = state.intl.criteria.filter((cr) => cr.group === g.key);
        if (!rows.length) return '';
        return '<div class="group"><h3>' + esc(g.name) + '</h3>' + rows.map((cr) => {
          const v = c.values[cr.key];
          return '<div class="crow"><span>' + esc(cr.name) + '</span><div class="bar"><div style="width:' + pct(v) +
            '"></div></div><span class="v">' + v.toFixed(2) + '</span></div>';
        }).join('') + '</div>';
      }).join('') + '</div>';
    $('detail').innerHTML = html;
  }

  function drawInternationalGuide() {
    $('guide-title').textContent = 'Band guide';
    const c = international(state.sel);
    const bands = state.intl ? state.intl.bands : [];
    $('guide').innerHTML = bands.map((b) =>
      '<div class="guide-row' + (c && c.band === b.band ? ' here' : '') + '"><div class="num" style="background:' +
      BAND_COLOURS[b.band].bg + ';color:' + BAND_COLOURS[b.band].fg + '">' + b.band + '</div>' +
      '<div><div class="title"><strong>' + esc(b.label) + '</strong>' +
      (c && c.band === b.band ? '<span>← ' + esc(names[state.sel] || state.sel) + '</span>' : '') + '</div>' +
      items(b.actions) + '</div></div>').join('');
  }

  // ---- Bilateral View panels ----
  // One row per partner: colour, name, band, trend, and the partner's part
  // of this country's conflict (or cooperation) as a percentage
  function partnerRows(list, count, total, what) {
    return '<div class="partners">' + list.map(([key, p]) => {
      const trend = trendText(p);
      const part = total ? Math.round(100 * count(p) / total) : 0;
      return '<button type="button" class="prow" data-key="' + esc(key) + '"><span class="dot" style="background:' +
        RELATION_COLOURS[p[0]].bg + '"></span><span>' + esc(names[key] || key) + ' <span class="n">· ' +
        esc(relationBand(p[0]).label) + (trend ? ' · ' + trend : '') + '</span></span><span class="n" title="' +
        count(p) + ' events">' + (part < 1 ? '<1' : part) + '% of ' + what + '</span></button>';
    }).join('') + '</div>';
  }

  function drawBilateralDetail() {
    if (!state.sel) return prompt('Hover over a country on the map to see every other country from its point of view; click to pin it.');
    if (state.other) return drawPairDetail(state.sel, state.other);
    const key = state.sel, name = names[key] || key;
    const all = Object.entries(partners());
    const judged = all.filter(([, p]) => p[0] > 0);
    const days = state.bil ? state.bil.window_days : 90;
    let html = '<div class="detail-head"><div><div class="iso">' + esc(key) + '</div><h2>' + esc(name) + '</h2></div>' +
      '<div class="badge" style="background:' + INK + ';color:#fff">Point of view</div></div>';
    if (!all.length) {
      html += '<p class="note">No recorded contact between ' + esc(name) + ' and other countries in the last ' + days + ' days.</p>';
      $('detail').innerHTML = html;
      return;
    }

    // Ranked by number of events, not by share (decision log 31.1), so a
    // large, tense relationship comes before a small one. Shown as the
    // partner's part of all this country's conflict or cooperation.
    const conflict = (p) => p[3];
    const coop = (p) => p[2] - p[3];
    const sum = (count) => all.reduce((t, [, p]) => t + count(p), 0);
    const top = (count) => judged.filter(([, p]) => count(p) > 0)
      .sort((a, b) => count(b[1]) - count(a[1]) || a[1][1] - b[1][1]).slice(0, 8);

    html += '<p style="margin:0;color:#3d4654">Contact with ' + all.length + ' countries in the last ' + days +
      ' days; ' + judged.length + ' with enough contact to judge. Click a country (here or on the map) to see why it has its colour.</p>' +
      '<div class="field"><span class="field-label">Most conflict with</span>' +
      partnerRows(top(conflict), conflict, sum(conflict), 'its conflict') + '</div>' +
      '<div class="field"><span class="field-label">Most cooperation with</span>' +
      partnerRows(top(coop), coop, sum(coop), 'its cooperation') + '</div>' +
      '<p class="note">Ranked by number of events, so partners that are much in the news rise to the top. ' +
      'Read the rank with the colour: high on the conflict list <em>and</em> Conflictual or Tense means the tension is ' +
      'both serious and large; high on the list but Mixed or better probably reflects how much the pair is reported, ' +
      'not a bad relationship (the same holds the other way round for cooperation).</p>';
    $('detail').innerHTML = html;
    for (const b of $('detail').querySelectorAll('.prow')) {
      b.addEventListener('click', () => { state.pinned = state.sel; explain(b.dataset.key); });
    }
  }

  // ---- One pair: why it has its colour ----
  function drawPairDetail(a, b) {
    const A = esc(names[a] || a), B = esc(names[b] || b);
    const p = partners(a)[b];
    const days = state.bil ? state.bil.window_days : 90;
    const need = state.bil ? state.bil.min_events : 20;
    const recentDays = (state.bil && state.bil.trend_recent_days) || 30;
    const band = p && p[0] > 0 ? relationBand(p[0]) : relationBand(0);
    const colour = p && p[0] > 0 ? RELATION_COLOURS[p[0]] : null;
    const share = (x) => Math.round(100 * x) + '%';

    let html = '<div class="detail-head"><div><div class="iso">' + esc(a) + ' – ' + esc(b) + '</div><h2>' + A + ' and ' + B +
      '</h2></div><div class="badge" style="' + (colour ? 'background:' + colour.bg + ';color:' + colour.fg
      : 'background:' + HATCH_CSS + ';color:' + INK) + ';font-size:13px;font-weight:600">' +
      esc(band ? band.label : 'Too little contact') + '</div></div>';

    if (!p) {
      html += '<p class="note">No recorded events between ' + A + ' and ' + B + ' in the last ' + days + ' days, so ' + B +
        ' is hatched. This means the news sources GDELT reads did not report the two together, not that relations are good.</p>';
    } else {
      const events = p[2], conflict = p[3], coop = events - conflict;
      const material = fld(p, 'material');
      const out = fld(p, 'out') ?? p[4], into = fld(p, 'in') ?? p[5];

      // Why: the band's meaning, and where the score sits among the cuts
      html += '<div class="field"><span class="field-label">Why this colour</span><p style="margin:0">' +
        esc(band.description.replace(/[.\s]*$/, '.')) + ' ' + share(conflict / events) + ' of the ' + events + ' events between them in the last ' +
        days + ' days were conflictual.</p></div>';

      if (p[0] === 0) {
        html += '<p class="note">That is fewer than the ' + need + ' events a pair needs before it is given a colour, so a few ' +
          'reports could swing it either way.</p>';
      } else if (state.bil.cuts) {
        const edges = [0].concat(state.bil.cuts, [1]);
        const lo = edges[p[0] - 1], hi = edges[p[0]];
        const range = p[0] === 1 ? 'below ' + hi.toFixed(2) : p[0] === 5 ? 'above ' + lo.toFixed(2)
          : 'from ' + lo.toFixed(2) + ' to ' + hi.toFixed(2);
        html += '<div class="field"><div class="score-row"><span class="field-label">Relation score</span>' +
          '<span style="font-size:13px"><strong>' + p[1].toFixed(2) + '</strong> <span style="color:#5b6472">' +
          esc(band.label) + ' covers ' + range + '</span></span></div><div class="track-wrap"><div class="track">' +
          [1, 2, 3, 4, 5].map((k) => '<div style="background:' + RELATION_COLOURS[k].bg + ';width:' + pct(edges[k] - edges[k - 1]) +
            '"></div>').join('') + '</div><div class="marker" style="left:' + pct(p[1]) + '"></div></div>' +
          '<p class="scale-ends"><span>0 = all conflict</span><span>1 = all cooperation</span></p></div>';
      }

      // What the events were
      const parts = material === undefined
        ? [['Cooperative', coop, RELATION_COLOURS[5].bg], ['Conflictual', conflict, RELATION_COLOURS[1].bg]]
        : [['Cooperative', coop, RELATION_COLOURS[5].bg], ['Verbal conflict', conflict - material, RELATION_COLOURS[2].bg],
           ['Material conflict', material, RELATION_COLOURS[1].bg]];
      html += '<div class="field"><span class="field-label">What the events were</span><div class="stack">' +
        parts.filter(([, n]) => n > 0).map(([label, n, bg]) => '<div title="' + label + ': ' + n + '" style="flex:' + n +
          ' 1 0;background:' + bg + '"></div>').join('') + '</div><ul class="items">' +
        parts.map(([label, n]) => '<li><strong>' + label + ':</strong> ' + n + ' (' + share(n / events) + ')</li>').join('') +
        '</ul>' + (material === undefined ? '' : '<p class="small">Verbal conflict is threats, accusations and demands; ' +
        'material conflict is force, coercion and sanctions.</p>') + '</div>';

      // Who started them
      html += '<div class="field"><span class="field-label">Who acted</span><ul class="items"><li>' + A + ' towards ' + B + ': ' +
        out + ' events (' + share(out / events) + ')</li><li>' + B + ' towards ' + A + ': ' + into + ' events (' +
        share(into / events) + ')</li></ul></div>';

      // Trend: last 30 days against the days before
      const recent = fld(p, 'recent'), rs = fld(p, 'recent_share'), es = fld(p, 'earlier_share');
      if (recent !== undefined) {
        const trend = trendText(p);
        const line = (label, n, s) => '<li>' + label + ': ' + (s === null ? 'no events' : share(1 - s) + ' conflictual (' +
          n + ' events)') + '</li>';
        html += '<div class="field"><span class="field-label">Recent change</span><ul class="items">' +
          line('Last ' + recentDays + ' days', recent, rs) + line('The ' + (days - recentDays) + ' days before', events - recent, es) +
          '</ul><p class="small">' + (trend ? '<strong>' + trend + '</strong>: the change is too large to be chance.'
          : p[0] === 0 ? 'Too little contact to judge a change.' : 'No clear change: the difference could be chance.') +
          '</p></div>';
      }

      // Place in the pinned country's conflict
      const all = Object.entries(partners(a));
      const total = all.reduce((t, [, q]) => t + q[3], 0);
      if (conflict > 0 && total > 0) {
        const rank = all.filter(([, q]) => q[3] > conflict).length + 1;
        html += '<p class="small">' + B + ' accounts for ' + share(conflict / total) + ' of ' + A + "'s conflictual events " +
          'with other countries (number ' + rank + ' of ' + all.length + ').</p>';
      }
    }

    html += '<div class="pair-buttons"><button type="button" id="pair-switch">See the map from ' + B + "'s point of view</button>" +
      '<button type="button" id="pair-back">Back to ' + A + "'s partners</button></div>";
    $('detail').innerHTML = html;
    $('pair-switch').addEventListener('click', () => pin(b));
    $('pair-back').addEventListener('click', () => explain(null));
  }

  function drawBilateralGuide() {
    $('guide-title').textContent = 'Relation guide';
    const bands = state.bil ? state.bil.bands : [];
    const pair = state.other ? partners()[state.other] : null;
    const here = pair ? pair[0] : null;
    $('guide').innerHTML = bands.map((b) =>
      '<div class="guide-row' + (b.band === here ? ' here' : '') + '"><div class="num" style="background:' +
      (b.band ? RELATION_COLOURS[b.band].bg : HATCH_CSS) + ';color:' + (b.band ? RELATION_COLOURS[b.band].fg : INK) + '">' +
      (b.band || '–') + '</div><div><div class="title"><strong>' + esc(b.label) + '</strong>' +
      (b.band === here ? '<span>← ' + esc(names[state.other]) + '</span>' : '') + '</div><p>' + esc(b.description) + '</p></div></div>').join('') +
      '<p style="margin:8px 0 0;font-size:12px;color:#5b6472">Based on cooperative and conflictual events between the two countries, in either direction, over the last ' +
      (state.bil ? state.bil.window_days : 90) + ' days. A pair needs at least ' + (state.bil ? state.bil.min_events : 20) +
      ' events to be judged. Bands are cut at fixed percentiles of all pairs over the reference period. ' +
      '↑ improving or ↓ worsening compares the last ' + ((state.bil && state.bil.trend_recent_days) || 30) +
      ' days with the days before, and shows only when the change is too large to be chance.</p>';
  }

  // ---- Putting it together ----
  function render() {
    for (const b of document.querySelectorAll('[data-view]')) b.setAttribute('aria-pressed', String(b.dataset.view === state.view));
    const when = state.date ? longDate(state.date) : '';
    const name = names[state.sel] || state.sel;
    const other = names[state.other] || state.other;
    const unpinText = 'Click ' + name + ' again, or the sea, to unpin.';
    if (state.view === 'international') {
      $('map-title').textContent = 'Country bands' + (when ? ', ' + when : '');
      $('map-sub').textContent = state.pinned
        ? name + ' is pinned. ' + unpinText + ' Click another country to pin that one.'
        : 'Hover over a country to see it; click to pin it.';
      drawInternationalDetail();
      drawInternationalGuide();
    } else {
      $('map-title').textContent = (state.sel ? 'Relations of ' + name : 'Relations between countries') + (when ? ', ' + when : '');
      $('map-sub').textContent = !state.sel || !state.pinned
        ? 'Hover over a country to see every other country coloured by its recent contact with it; click to pin it.'
        : state.other
          ? name + ' and ' + other + ' are explained below. Click ' + other + ' again to see the map from its side, or another country to compare. ' + unpinText
          : name + ' is pinned. Click any other country to see why it has its colour. ' + unpinText;
      drawBilateralDetail();
      drawBilateralGuide();
    }
    group.classList.toggle('spot', state.view === 'international' && !!state.sel);
    drawCard();
    recolour();
    drawLegend();
    drawLabels();
  }

  // Show a country (hover or pin), outlined: thick when pinned, thinner on hover
  function show(key) {
    for (const p of group.querySelectorAll('.sel, .other')) p.classList.remove('sel', 'pinned', 'other');
    state.sel = key;
    if (state.other) for (const p of pathsByKey[state.other] || []) { p.classList.add('other'); group.appendChild(p); }
    for (const p of pathsByKey[key] || []) {
      p.classList.add('sel');
      p.classList.toggle('pinned', state.pinned === key);
      group.appendChild(p);
    }
    $('find-country').value = key || '';
    render();
  }

  function pin(key) {
    state.pinned = key;
    state.other = null;
    show(key);
  }

  function unpin() {
    state.pinned = null;
    state.other = null;
    show(state.sel);
  }

  // Bilateral View: explain the pair (pinned country, key), or close it
  function explain(key) {
    state.other = key;
    show(state.sel);
  }

  // ---- The card on the map: the current country (or pair) at a glance ----
  function drawCard() {
    const card = $('map-card');
    if (!state.sel) {
      card.innerHTML = '<span class="muted">Hover over a country</span>';
      return;
    }
    const name = esc(names[state.sel] || state.sel);
    const more = '<a href="#detail" class="more">Details below ↓</a>';
    const chip = (colour, text) => '<span class="chip" style="background:' + colour.bg + ';color:' + colour.fg + '">' + esc(text) + '</span>';
    let html;
    if (state.view === 'international') {
      const c = international(state.sel);
      html = '<strong>' + name + '</strong> ' + (c ? chip(BAND_COLOURS[c.band], 'Band ' + c.band) +
        '<div>' + esc(state.intl.bands.find((b) => b.band === c.band).label) + '</div>' : '<div class="muted">Not scored on this date</div>');
    } else if (state.other) {
      const p = partners()[state.other];
      const B = esc(names[state.other] || state.other);
      html = '<strong>' + name + ' – ' + B + '</strong> ' + (p && p[0] > 0 ? chip(RELATION_COLOURS[p[0]], relationBand(p[0]).label) : '') +
        '<div>' + (p ? p[2] + ' events, ' + Math.round(100 * p[3] / p[2]) + '% conflictual' +
        (trendText(p) ? ' · ' + trendText(p) : '') : 'No recorded contact') + '</div>';
    } else {
      const list = Object.values(partners());
      html = '<strong>' + name + '</strong> ' + chip({ bg: INK, fg: '#fff' }, 'Point of view') + '<div>' +
        list.filter((p) => p[0] > 0).length + ' countries with enough contact to judge' +
        (state.pinned ? '; click one to see why' : '') + '</div>';
    }
    card.innerHTML = html + (state.pinned ? more : '');
  }

  async function loadDate(day) {
    state.date = day;
    try {
      const [intl, bil] = await Promise.all([
        getJSON(DATA + day + '/international.json'),
        getJSON(DATA + day + '/bilateral.json').catch(() => null)
      ]);
      state.intl = intl;
      state.bil = bil;
    } catch (error) {
      showError('Could not load the data for ' + day + ' (' + error.message + ').');
      state.intl = null;
      state.bil = null;
    }
    render();
  }

  function showError(text) {
    $('load-error').innerHTML = text + ' Export it with <code>python -m src.export_web</code>, serve the page with ' +
      '<code>python -m src.serve_web</code> and open <code>http://localhost:8000/src/web/</code>.';
    $('load-error').classList.remove('hidden');
  }

  for (const b of document.querySelectorAll('[data-view]')) {
    b.addEventListener('click', () => {
      state.view = b.dataset.view;
      if (state.view === 'international') state.other = null;
      show(state.sel);
    });
  }
  $('date-select').addEventListener('change', (e) => loadDate(e.target.value));

  // ---- Date slider: oldest date on the left, Live on the right ----
  let dates = [];      // oldest first
  let playing = null;  // the timer while playing

  function syncSlider() {
    const i = dates.indexOf(state.date);
    $('date-slider').value = String(Math.max(i, 0));
    $('date-slider-label').textContent = state.date
      ? (i === dates.length - 1 ? 'Live: ' : 'Replay: ') + longDate(state.date) : '';
    $('date-select').value = state.date || '';
  }

  async function goTo(i) {
    await loadDate(dates[i]);
    syncSlider();
  }

  function stop() {
    clearInterval(playing);
    playing = null;
    $('play').textContent = 'Play';
    $('play').setAttribute('aria-pressed', 'false');
  }

  $('date-slider').addEventListener('input', (e) => { stop(); goTo(Number(e.target.value)); });
  $('date-select').addEventListener('change', () => { stop(); syncSlider(); });
  $('play').addEventListener('click', () => {
    if (playing) { stop(); return; }
    let i = dates.indexOf(state.date);
    if (i >= dates.length - 1) i = -1;  // at the end: start again from the oldest
    $('play').textContent = 'Pause';
    $('play').setAttribute('aria-pressed', 'true');
    const step = async () => {
      i += 1;
      if (i >= dates.length) { stop(); return; }
      await goTo(i);
    };
    step();
    playing = setInterval(step, 900);
  });

  async function start() {
    buildMap(await getJSON('world.json'));
    applyView();
    let index = null;
    try {
      index = await getJSON(DATA + 'index.json');
    } catch (error) {
      showError('No exported data found.');
    }
    dates = index ? index.dates.slice() : [];
    const newest = dates.slice().reverse();
    $('date-select').innerHTML = newest.map((d, i) =>
      '<option value="' + d + '">' + (i === 0 ? 'Live: ' : 'Replay: ') + longDate(d) + '</option>').join('');
    $('date-slider').max = String(Math.max(dates.length - 1, 0));
    $('timeline').classList.toggle('hidden', dates.length < 2);
    if (dates.length) {
      await loadDate(newest[0]);
      syncSlider();
    } else {
      if (index) showError('No dates exported yet.');
      render();
    }
    show(state.sel);
  }

  start();
})();
