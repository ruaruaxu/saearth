'use strict';
// SAEarth concept explorer: a static single-page site. Routes (hash): #<embedding> browse, #<embedding>/<dimension>
// concept page, #<embedding>/map semantic map, #<embedding>/themes theme maps, #alphaearth/raw[/<band>] the
// original AlphaEarth dimensions. Data comes from data/ (relative paths).

// One color per joint theme (identity colors with a legend): the paper's blue and red for water and settlements,
// colorblind-safe Okabe-Ito hues for the rest.
const THEME_COLORS = {
  'Arid drylands': '#E69F00',
  'Agricultural fields': '#CC79A7',
  'Forests and clearings': '#009E73',
  'Mountain terrain': '#8C6D31',
  'Roads and waterways': '#000000',
  'Snow and ice': '#56B4E9',
  'Water and shorelines': '#2B6CB0',
  'Built-up settlements': '#C8423B',
};
const LEVELS = { 1: '0–127', 2: '128–383', 3: '384–895', 4: '896–2,047' };
const PAGE = 120;
const app = document.getElementById('app');
const tooltip = document.getElementById('tooltip');
const number = new Intl.NumberFormat('en-US');
const cache = new Map();
const state = { q: '', theme: 'all', level: 'all', faithful: false, sort: 'share', layout: 'grid', shown: PAGE, group: false };
const mapState = { q: '', theme: null, color: 'theme' };
const expanded = new Set();  // parents opened in the grouped list
const LEVEL_COLORS = { 1: '#2B6CB0', 2: '#5F93CC', 3: '#94B6DE', 4: '#C3D4EA' };  // gray-blue ramp, coarsest darkest
const LEVEL_RADIUS = { 1: 7, 2: 5.5, 3: 4.5, 4: 3.5 };
const scrollMemory = {};
let site = null;
let lastRoute = null;

function esc(value) {
  return String(value).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}
function f1(value) { return value.toFixed(3); }
function pct(fraction) {
  const p = fraction * 100;
  if (p === 0) return '0%';
  if (p >= 10) return `${p.toFixed(0)}%`;
  if (p >= 1) return `${p.toFixed(1)}%`;
  if (p >= 0.1) return `${p.toFixed(2)}%`;
  return `${p.toPrecision(2)}%`;
}
function dot(theme) { return `<i class="dot" style="background:${THEME_COLORS[theme]}" data-tip="${esc(theme)}" aria-label="${esc(theme)}"></i>`; }
function embedding(id) { return site.embeddings.find(e => e.id === id); }
function other(id) { return site.embeddings.find(e => e.id !== id); }

async function getJSON(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path}: ${response.status}`);
  return response.json();
}
function load(id) {
  if (!cache.has(id)) {
    const hier = id === 'alphaearth' ? getJSON('data/alphaearth_hierarchy.json') : Promise.resolve(null);
    cache.set(id, Promise.all([getJSON(embedding(id).data), hier]).then(([d, h]) => {
      for (const c of d.concepts) {
        c.text = `${c.label} ${c.interpretation}`.toLowerCase();
        if (h) Object.assign(c, h.concepts[c.dimension]);
      }
      return { concepts: d.concepts, byDim: new Map(d.concepts.map(c => [c.dimension, c])), hierarchy: Boolean(h) };
    }));
  }
  return cache.get(id);
}
// Decoder weights linking the 64 original AlphaEarth dimensions (bands A00-A63) and the SAE concepts.
const RAW_EMB = 'alphaearth';
let rawLinks = null;
function loadRaw() {
  if (!rawLinks) rawLinks = getJSON('data/alphaearth_raw_dims.json');
  return rawLinks;
}
// Image-center coordinates of the example images, rounded to about 100 m.
let coordinates = null;
function loadCoordinates() {
  if (!coordinates) coordinates = getJSON('data/example_coordinates.json');
  return coordinates;
}
function band(d) { return `A${String(d).padStart(2, '0')}`; }
function signed(w) { return `${w >= 0 ? '+' : '−'}${Math.abs(w).toFixed(2)}`; }

const SHARE_TIP = "Activation mass: the sum of the dimension's activations over all location-years as a share of the sum over all SAE dimensions";
const F1_TIP = "Fidelity on 100 held-out locations. Given only the interpretation, an LLM annotator decides whether each image matches it. The ground truth is whether the dimension activates (top third of its nonzero activations) or is zero. An F1 of 1 means the interpretation separates the two groups perfectly; an annotator answering at random scores 0.5";
// One faithful, verbatim example description per embedding for the browse intro.
const INTRO_EXAMPLES = {
  alphaearth: { dimension: 76, quote: 'dark, winding hedgerows, tree belts, and wooded drainage corridors' },
  tessera: { dimension: 1659, quote: 'green, irregularly shaped fields divided by thin dark hedgerows and tree lines' },
};

function introDetails(emb, s) {
  const x = INTRO_EXAMPLES[emb];
  return `<details class="about">
          <summary>How it works</summary>
          <p>For example, the description of <a href="#${emb}/${x.dimension}">dimension ${x.dimension}</a> includes &ldquo;${esc(x.quote)}&rdquo;.
          An LLM agent wrote these descriptions from Sentinel-2 images, and we confirmed that they faithfully describe the
          SAE dimensions: on held-out locations, ${(s.faithful * 100).toFixed(1)}% of descriptions let an LLM annotator tell
          where the dimension is active (test F1 &ge; 0.69).</p>
          <p>Overall, our pipeline can be used to generate <em>interpretable</em>, sparse geospatial embeddings in which
          each dimension has a natural-language description.</p>
        </details>`;
}

const PARENT_TIP = "Matryoshka levels run from coarse (L1) to fine-grained (L4). A concept's parent is the concept of an earlier level that is most often active together with it. Grouping lists each parent with its children beneath it";
const faithfulTip = () => `An interpretation is faithful when its test F1 is at least ${site.faithful_f1}, the F1 threshold above which most human evaluations say they agree with an interpretation`;

function route() {
  const parts = location.hash.replace(/^#\/?/, '').split('/').filter(Boolean);
  const ids = site.embeddings.map(e => e.id);
  const known = ids.includes(parts[0]);
  const emb = known ? parts[0] : ids[0];
  const head = (known ? parts[1] : parts[0]) || '';
  const sub = known ? parts[2] : parts[1];
  if (head === 'raw' && emb === RAW_EMB) return { emb, view: 'raw', dim: /^\d+$/.test(sub || '') ? Number(sub) : null };
  const view = head === 'map' ? 'map' : head === 'themes' ? 'themes' : /^\d+$/.test(head) ? 'concept' : 'browse';
  return { emb, view, dim: view === 'concept' ? Number(head) : null };
}

function renderHeader(r) {
  document.getElementById('embedding-switch').innerHTML = site.embeddings.map(e =>
    `<button type="button" data-emb="${e.id}" aria-pressed="${e.id === r.emb}">${esc(e.name)}</button>`).join('');
  const views = [['browse', 'Concepts', ''], ['map', 'Semantic map', '/map'], ['themes', 'Theme maps', '/themes']];
  if (r.emb === RAW_EMB) views.push(['raw', 'Original dimensions', '/raw']);
  document.getElementById('view-nav').innerHTML = views.map(([view, name, suffix]) => {
    const current = r.view === view || (view === 'browse' && r.view === 'concept');
    return `<a href="#${r.emb}${suffix}"${current ? ' aria-current="page"' : ''}>${name}</a>`;
  }).join('');
}

function stats(list) {
  const values = list.map(c => c.test_f1).sort((a, b) => a - b);
  const n = values.length;
  const median = n % 2 ? values[(n - 1) / 2] : (values[n / 2 - 1] + values[n / 2]) / 2;
  return { n, median, faithful: list.filter(c => c.faithful).length / n };
}

function matches(c, query) {
  const tokens = query.toLowerCase().split(/\s+/).filter(Boolean);
  if (tokens.length === 1 && /^\d+$/.test(tokens[0]) && c.dimension === Number(tokens[0])) return true;
  return tokens.every(t => c.text.includes(t));
}

function filtered(data) {
  const list = data.concepts.filter(c =>
    (state.theme === 'all' || c.theme === state.theme) &&
    (state.level === 'all' || c.level === Number(state.level)) &&
    (!state.faithful || c.faithful) && matches(c, state.q));
  const sorters = {
    f1: (a, b) => b.test_f1 - a.test_f1 || a.dimension - b.dimension,
    share: (a, b) => b.activation_share - a.activation_share || a.dimension - b.dimension,
    dimension: (a, b) => a.dimension - b.dimension,
  };
  return list.sort(sorters[state.sort]);
}

// Browse

function renderBrowse(emb, data) {
  const e = embedding(emb);
  const s = stats(data.concepts);
  const option = (value, text, selected) => `<option value="${esc(value)}"${selected ? ' selected' : ''}>${esc(text)}</option>`;
  app.innerHTML = `
  <div class="browse">
    <aside class="sidebar">
      <div class="intro">
        <h1>${esc(e.name)} concepts</h1>
        <p>Each concept is one dimension of a sparse autoencoder (SAE) trained on the ${esc(e.name)} embedding, paired with
        a natural-language description of the satellite imagery pattern the dimension captures.</p>
        ${introDetails(emb, s)}
      </div>
      <div class="stats">
        <div class="stat"><strong>${number.format(s.n)}</strong><span>concepts</span></div>
        <div class="stat"><strong>${f1(s.median)}</strong><span><span class="hint" data-tip="${F1_TIP}">median test F1</span></span></div>
        <div class="stat"><strong>${(s.faithful * 100).toFixed(1)}%</strong><span><span class="hint" data-tip="${faithfulTip()}">faithful</span></span></div>
      </div>
      <div class="filters">
        <label>Search<input type="search" id="q" placeholder="Words or a dimension number" autocomplete="off"></label>
        <label>Theme<select id="theme">${option('all', 'All themes', state.theme === 'all')}${site.themes.map(t =>
          option(t.name, t.name, state.theme === t.name)).join('')}</select></label>
        <label>Matryoshka level<select id="level">${option('all', 'All levels', state.level === 'all')}${[1, 2, 3, 4].map(l =>
          option(String(l), `Level ${l} (dimensions ${LEVELS[l]})`, state.level === String(l))).join('')}</select></label>
        <label class="check"><input type="checkbox" id="faithful"${state.faithful ? ' checked' : ''}> <span class="hint" data-tip="${faithfulTip()}">Faithful</span> only</label>
        <label>Sort by<select id="sort">${option('share', 'Activation share, highest first', state.sort === 'share')}${option('f1',
          'Test F1, highest first', state.sort === 'f1')}${option('dimension', 'Dimension', state.sort === 'dimension')}</select></label>
        ${data.hierarchy ? `<label class="check"><input type="checkbox" id="group"${state.group ? ' checked' : ''}> Group by <span class="hint" data-tip="${PARENT_TIP}">Matryoshka parent</span></label>` : ''}
      </div>
      <div class="use-code">
        <div class="use-code-head"><strong>Use our code!</strong><button type="button" class="button copy">Copy</button></div>
        <pre class="code"><code>pip install saearth</code></pre>
        <p>Encode any ${esc(e.name)} embedding with <code>saearth.encode</code>. See the
        <a href="https://github.com/ruaruaxu/saearth#quickstart">quickstart</a>.</p>
      </div>
    </aside>
    <section aria-label="Concepts">
      <div class="result-bar">
        <p id="count" role="status"></p>
        <div class="layout-toggle" role="group" aria-label="Layout">
          <button type="button" data-layout="grid" aria-pressed="${state.layout === 'grid'}">Grid</button>
          <button type="button" data-layout="list" aria-pressed="${state.layout === 'list'}">List</button>
        </div>
      </div>
      <div id="results"></div>
    </section>
  </div>`;
  const q = document.getElementById('q');
  q.value = state.q;
  const update = () => { state.shown = PAGE; renderResults(emb, data); };
  q.addEventListener('input', () => { state.q = q.value; update(); });
  for (const id of ['theme', 'level', 'sort']) {
    document.getElementById(id).addEventListener('change', ev => { state[id] = ev.target.value; update(); });
  }
  document.getElementById('faithful').addEventListener('change', ev => { state.faithful = ev.target.checked; update(); });
  const group = document.getElementById('group');
  if (group) group.addEventListener('change', ev => {
    state.group = ev.target.checked;
    if (state.group) {
      state.layout = 'list';
      for (const b of app.querySelectorAll('.layout-toggle button')) b.setAttribute('aria-pressed', String(b.dataset.layout === 'list'));
    }
    update();
  });
  const copy = app.querySelector('.use-code .copy');
  copy.addEventListener('click', async () => {
    await navigator.clipboard.writeText(app.querySelector('.use-code code').textContent);
    copy.textContent = 'Copied';
    setTimeout(() => { copy.textContent = 'Copy'; }, 1500);
  });
  app.querySelector('.layout-toggle').addEventListener('click', ev => {
    const button = ev.target.closest('button[data-layout]');
    if (!button) return;
    state.layout = button.dataset.layout;
    state.group = false;
    const group = document.getElementById('group');
    if (group) group.checked = false;
    for (const b of app.querySelectorAll('.layout-toggle button')) b.setAttribute('aria-pressed', String(b === button));
    renderResults(emb, data);
  });
  renderResults(emb, data);
}

// The filtered concepts nested under their nearest filtered ancestor; children of closed parents are hidden.
function grouped(list, byDim) {
  const kept = new Set(list.map(c => c.dimension));
  const kids = new Map();
  const roots = [];
  for (const c of list) {
    let p = c.parent;
    while (p != null && !kept.has(p)) p = byDim.get(p).parent;
    if (p == null) roots.push(c);
    else (kids.get(p) || kids.set(p, []).get(p)).push(c);
  }
  const out = [];
  const walk = (c, depth) => {
    const children = kids.get(c.dimension) || [];
    out.push({ c, depth, children: children.length });
    if (expanded.has(c.dimension)) for (const k of children) walk(k, depth + 1);
  };
  for (const r of roots) walk(r, 0);
  return out;
}

function rowHTML(emb, c, byDim, nested = false) {
  const thumb = c.examples.length ? `<img src="${c.examples[0].src}" alt="" loading="lazy" width="128" height="128">` : '<img alt="">';
  const parent = c.parent != null ? byDim.get(c.parent) : null;
  const family = c.children_total === undefined ? '' :
    `<span class="meta sub">${parent && !nested ? `<span>Parent: ${esc(parent.label)}</span>` : ''}${c.children.length ? `<span>${c.children.length} ${c.children.length === 1 ? 'child' : 'children'}</span>` : ''}</span>`;
  return `<a class="row" href="#${emb}/${c.dimension}">${thumb}
    <span><span class="label">${esc(c.label)}</span><span class="meta"><span>Dimension ${c.dimension}</span><span>L${c.level}</span>
      <span>${dot(c.theme)}${esc(c.theme)}</span></span>${family}</span>
    <span class="numbers">Test F1 ${f1(c.test_f1)}<br><span class="hint" data-tip="${SHARE_TIP}">Share</span> ${pct(c.activation_share)}</span></a>`;
}

function renderResults(emb, data) {
  const list = filtered(data);
  const tree = state.group && data.hierarchy;
  const nodes = tree ? grouped(list, data.byDim) : null;
  const total = tree ? nodes.length : list.length;
  const shown = (tree ? nodes : list).slice(0, state.shown);
  document.getElementById('count').textContent = tree
    ? `${number.format(list.length)} concepts under their Matryoshka parents; open a parent to see its children`
    : `Showing ${number.format(shown.length)} of ${number.format(list.length)} concepts` +
      (list.length < data.concepts.length ? ` (${number.format(data.concepts.length)} in total)` : '');
  const thumb = c => c.examples.length ? `<img src="${c.examples[0].src}" alt="" loading="lazy" width="128" height="128">` : '<img alt="">';
  const items = tree
    ? `<div class="list">${shown.map(({ c, depth, children }) => `
        <div class="trow${depth ? ' nested' : ''}" style="--depth:${depth}">${children
          ? `<button type="button" class="twist" data-dim="${c.dimension}" aria-expanded="${expanded.has(c.dimension)}"
              title="${expanded.has(c.dimension) ? 'Hide' : 'Show'} ${children} ${children === 1 ? 'child' : 'children'}">${expanded.has(c.dimension) ? '▾' : '▸'}<small>${children}</small></button>`
          : '<span></span>'}${rowHTML(emb, c, data.byDim, true)}</div>`).join('')}</div>`
    : state.layout === 'grid'
    ? `<div class="grid">${shown.map(c => `
        <a class="card" href="#${emb}/${c.dimension}">${thumb(c)}
          <div class="body"><span class="label">${esc(c.label)}</span>
            <span class="meta"><span>Dimension ${c.dimension}</span><span>L${c.level}</span><span>Test F1 ${f1(c.test_f1)}</span></span>
            <span class="meta"><span>${dot(c.theme)}${esc(c.theme)}</span></span></div></a>`).join('')}</div>`
    : `<div class="list">${shown.map(c => rowHTML(emb, c, data.byDim)).join('')}</div>`;
  const more = total > shown.length ? `<button type="button" class="button more" id="more">Show more</button>` : '';
  const empty = list.length ? '' : '<p class="empty">No concepts match these filters.</p>';
  const results = document.getElementById('results');
  results.innerHTML = items + more + empty;
  if (more) {
    document.getElementById('more').addEventListener('click', () => { state.shown += PAGE; renderResults(emb, data); });
  }
  if (tree && list.length) results.querySelector('.list').addEventListener('click', ev => {
    const button = ev.target.closest('.twist');
    if (!button) return;
    const d = Number(button.dataset.dim);
    if (expanded.has(d)) expanded.delete(d); else expanded.add(d);
    renderResults(emb, data);
  });
}

// Concept page

function ramp(max) {
  const stops = site.map_colors.map((c, i) => `${c} ${(100 * i) / (site.map_colors.length - 1)}%`).join(', ');
  // Square-root scale: half way along the bar is a quarter of the maximum.
  return `<div class="ramp"><div class="bar" style="background:linear-gradient(to right, ${stops})"></div>
    <div class="ticks"><span style="left:0">0%</span><span style="left:50%">${pct(max / 4)}</span><span style="left:100%">${pct(max)}</span></div></div>`;
}

function snippet(emb, c) {
  const e = embedding(emb);
  const read = emb === 'tessera'
    ? `x = saearth.unit_length(np.load("my_tessera_embeddings.npy"))  # [n, ${e.input_dim}]`
    : `x = np.load("my_alphaearth_embeddings.npy")  # [n, ${e.input_dim}] float32`;
  return [
    'import numpy as np',
    'import saearth',
    '',
    `sae = saearth.load_sae("${emb}")`,
    read,
    'codes = saearth.encode(sae, x)  # [n, 2048], about 4 nonzero per row',
    `activation = codes[:, ${c.dimension}]  # ${c.label}`,
  ].join('\n');
}

function linkList(emb, ids, byDim) {
  return `<div class="links">${ids.map(d => byDim.get(d)).map(c => `
    <a href="#${emb}/${c.dimension}"><span class="name">${dot(c.theme)}${esc(c.label)}</span>
      <span class="num">Dimension ${c.dimension}, test F1 ${f1(c.test_f1)}</span></a>`).join('')}</div>`;
}

function renderConcept(emb, data, dim) {
  const e = embedding(emb);
  const o = other(emb);
  const c = data.byDim.get(dim);
  if (!c) {
    app.innerHTML = `<p class="empty">Dimension ${dim} is not one of the interpreted ${esc(e.name)} concepts.
      <a href="#${emb}">All ${esc(e.name)} concepts</a></p>`;
    return;
  }
  document.title = `${c.label} (${e.name} dimension ${c.dimension}), SAEarth concept explorer`;
  const position = data.concepts.indexOf(c);
  const previous = data.concepts[position - 1];
  const next = data.concepts[position + 1];
  const n = c.examples.length;
  app.innerHTML = `
  <article class="concept">
    <div class="crumbs"><a href="#${emb}">All ${esc(e.name)} concepts</a><span>${esc(e.name)} dimension ${c.dimension}</span></div>
    <h1>${esc(c.label)}</h1>
    <dl class="facts">
      <div><dt>Dimension</dt><dd>${c.dimension}</dd></div>
      <div><dt>Matryoshka level</dt><dd>L${c.level} (${LEVELS[c.level]})</dd></div>
      <div><dt>Theme</dt><dd>${dot(c.theme)}${esc(c.theme)}</dd></div>
      <div><dt><span class="hint" data-tip="${F1_TIP}">Test F1</span></dt><dd>${f1(c.test_f1)}</dd></div>
      <div><dt><span class="hint" data-tip="${faithfulTip()}">Faithful</span></dt><dd>${c.faithful ? '<span class="badge">Yes</span>' : 'No'}</dd></div>
      <div><dt><span class="hint" data-tip="${SHARE_TIP}">Activation share</span></dt><dd>${pct(c.activation_share)}</dd></div>
    </dl>
    <p class="interpretation">${esc(c.interpretation)}</p>

    <h2>Strongest activations</h2>
    <div class="examples">${c.examples.map((x, i) => `
      <figure><a class="gmap" data-img="${x.src.split('/').pop().split('.')[0]}" target="_blank" rel="noopener" title="Open this location in Google Maps">
        <img src="${x.src}" alt="Example ${i + 1}, ${x.year}" width="128" height="128"><figcaption>${x.year} <span class="maplink">Google Maps ↗</span></figcaption></a></figure>`).join('')}</div>
    <p class="note">Annual Sentinel-2 RGB composites, ${site.image_km} km across, of the ${n === 1 ? 'location-year' : `${n} location-years`}
      where this dimension is most active, one per location. Select an image to open its location in Google Maps
      (satellite view with current imagery, which can differ from the year shown).</p>

    <h2>Where it activates</h2>
    <div class="map"><img src="${c.map.src}" alt="World map of where ${esc(c.label)} is active" loading="lazy"></div>
    <div class="legend"><span>Share of location-years where it is active</span>${ramp(c.map.max)}</div>
    <p class="note">${site.concept_map.grid_degrees}° cells with at least ${site.concept_map.min_locations} locations; blank cells have no activation or too few locations.</p>

    <div class="two">
      <section><h2>Similar ${esc(e.name)} concepts</h2>${linkList(emb, c.similar, data.byDim)}</section>
      <section><h2>Closest ${esc(o.name)} concepts</h2><div id="cross"><p class="note">Loading</p></div></section>
    </div>
    <p class="note">Similarity of the written descriptions.</p>

    ${data.hierarchy ? hierarchySection(emb, c, data.byDim) : ''}

    ${emb === RAW_EMB ? `<h2>In the original embedding</h2><div id="raw-links"><p class="note">Loading</p></div>
    <p class="note">The concept's direction in the 64 original AlphaEarth dimensions (its decoder weights), largest first: blue raises the dimension, red lowers it.</p>` : ''}

    <h2>Use it in code</h2>
    <pre class="code"><button type="button" class="button copy">Copy</button><code>${esc(snippet(emb, c))}</code></pre>
    <p class="note">Install the <code>saearth</code> package and models from the
      <a href="https://github.com/ruaruaxu/saearth">SAEarth repository</a>.</p>

    <nav class="pager" aria-label="Neighboring dimensions">
      <span>${previous ? `<a href="#${emb}/${previous.dimension}">Previous: dimension ${previous.dimension}</a>` : ''}</span>
      <span>${next ? `<a href="#${emb}/${next.dimension}">Next: dimension ${next.dimension}</a>` : ''}</span>
    </nav>
  </article>`;
  const copy = app.querySelector('.copy');
  copy.addEventListener('click', async () => {
    await navigator.clipboard.writeText(app.querySelector('pre.code code').textContent);
    copy.textContent = 'Copied';
    setTimeout(() => { copy.textContent = 'Copy'; }, 1500);
  });
  loadCoordinates().then(coords => {
    for (const a of app.querySelectorAll('a.gmap')) {
      const [lat, lon] = coords[a.dataset.img];
      a.href = `https://www.google.com/maps/@?api=1&map_action=map&center=${lat},${lon}&zoom=16&basemap=satellite`;
    }
  });
  if (emb === RAW_EMB) loadRaw().then(raw => {
    const target = document.getElementById('raw-links');
    const rows = raw.concepts[c.dimension];
    const max = Math.max(...rows.map(([, w]) => Math.abs(w)));
    if (target) target.innerHTML = `<div class="bars">${rows.map(([d, w]) => `
      <a href="#${RAW_EMB}/raw/${d}"><strong class="band">${band(d)}</strong>
        <span class="wbar"><i class="${w >= 0 ? 'pos' : 'neg'}" style="width:${(100 * Math.abs(w) / max).toFixed(0)}%"></i></span>
        <span class="num">${signed(w)}</span></a>`).join('')}</div>`;
  });
  load(o.id).then(od => {
    const target = document.getElementById('cross');
    if (target) target.innerHTML = linkList(o.id, c.similar_other, od.byDim);
  });
}

// Matryoshka hierarchy

function mini(emb, c, note) {
  const img = c.examples.length ? `<img src="${c.examples[0].src}" alt="" loading="lazy" width="128" height="128">` : '<img alt="">';
  return `<a class="mini" href="#${emb}/${c.dimension}">${img}<span><span class="label">${esc(c.label)}</span>
    <span class="meta"><span>L${c.level}</span><span>Dimension ${c.dimension}</span>${note ? `<span>${note}</span>` : ''}</span></span></a>`;
}

function hierarchySection(emb, c, byDim) {
  const parent = c.parent != null ? byDim.get(c.parent) : null;
  const kids = c.children.map(([d, s]) => mini(emb, byDim.get(d), `co-active ${pct(s)}`)).join('');
  return `<h2>Matryoshka hierarchy</h2>
    <div class="hier">
      <section><h3>Parent</h3>${parent ? mini(emb, parent, `co-active ${pct(c.containment)}`) : '<p class="note">Level 1 concepts have no parent.</p>'}</section>
      <section><h3>Children${c.children.length ? ` (${c.children.length})` : ''}</h3>${kids ? `<div class="minis">${kids}</div>` : '<p class="note">No interpreted concept has this one as its parent.</p>'}${c.children_total > c.children.length ? `<p class="note">Plus ${c.children_total - c.children.length} child ${c.children_total - c.children.length === 1 ? 'dimension' : 'dimensions'} without an interpretation.</p>` : ''}</section>
    </div>
    <p class="note">A concept's parent is the earlier-level concept most often active on the same location-years. Co-active is
      the share of the child's active location-years on which the parent is also active.</p>`;
}

// Original AlphaEarth dimensions

function renderRaw(data, raw, focus) {
  const thumb = (c, cls) => c.examples.length ? `<img class="${cls}" src="${c.examples[0].src}" alt="" loading="lazy" width="128" height="128" title="${esc(c.label)}">` : '';
  const node = ({ dimension, weight }, max) => {
    const c = data.byDim.get(dimension);
    const parent = c.parent != null ? data.byDim.get(c.parent) : null;
    const n = c.children.length;
    const head = `${thumb(c, 'tiny')}<span class="name"><span class="title">${dot(c.theme)}${esc(c.label)}</span>
        <span class="meta"><span>L${c.level}</span>${parent ? `<span>Parent: ${esc(parent.label)}</span>` : ''}${n ? `<span class="kids">▸ ${n} ${n === 1 ? 'child' : 'children'}</span>` : ''}</span></span>
        <span class="wbar"><i class="${weight >= 0 ? 'pos' : 'neg'}" style="width:${(100 * Math.abs(weight) / max).toFixed(0)}%"></i></span>
        <span class="num">${signed(weight)}</span>`;
    if (!n) return `<a class="cnode leaf" href="#${RAW_EMB}/${dimension}">${head}</a>`;
    const kids = c.children.map(([d, s]) => mini(RAW_EMB, data.byDim.get(d), `co-active ${pct(s)}`)).join('');
    return `<details class="cnode"><summary>${head}</summary>
      <div class="cnode-body"><p class="meta"><a href="#${RAW_EMB}/${dimension}">Open concept ${dimension}</a><span>test F1 ${f1(c.test_f1)}</span></p>
        <div class="minis">${kids}</div></div></details>`;
  };
  app.innerHTML = `
  <div class="view-head">
    <div><h1>Original AlphaEarth dimensions</h1>
      <p>Each of the 64 dimensions of the AlphaEarth embedding (bands A00–A63) mixes concepts from several themes; the SAE
      separates them. Open a dimension to see the concepts whose direction raises (blue) or lowers (red) it most, by
      decoder weight. Select a concept to open it, or expand one with children to see its Matryoshka children.</p></div>
  </div>
  <div class="raw-tree">${raw.dims.map(d => {
    const all = [...d.top_concepts, ...d.bottom_concepts];
    const max = Math.max(...all.map(x => Math.abs(x.weight)));
    const themes = [...new Set(all.map(x => data.byDim.get(x.dimension).theme))];
    return `
    <details class="rdim" id="raw-${d.dimension}"${focus === d.dimension ? ' open' : ''}>
      <summary><strong class="band">${band(d.dimension)}</strong>
        <span class="strip">${d.top_concepts.slice(0, 4).map(x => thumb(data.byDim.get(x.dimension), 'tiny pos')).join('')}<span class="gap"></span>${d.bottom_concepts.slice(0, 4).map(x => thumb(data.byDim.get(x.dimension), 'tiny neg')).join('')}</span>
        <span class="mix">${themes.map(dot).join('')} ${themes.length} themes</span></summary>
      <div class="two rdim-body">
        <section><h3>Concepts that raise ${band(d.dimension)}</h3>${d.top_concepts.map(x => node(x, max)).join('')}</section>
        <section><h3>Concepts that lower ${band(d.dimension)}</h3>${d.bottom_concepts.map(x => node(x, max)).join('')}</section>
      </div>
    </details>`;
  }).join('')}</div>`;
  if (focus !== null) {
    const target = document.getElementById(`raw-${focus}`);
    if (target) requestAnimationFrame(() => target.scrollIntoView());
  }
}

// Semantic map

function renderMap(emb, data) {
  const e = embedding(emb);
  const W = 1000, H = 720, P = 16;
  app.innerHTML = `
  <div class="view-head">
    <div><h1>Semantic map of ${esc(e.name)} concepts</h1>
      <p>Concepts with similar descriptions sit close together. Colors mark the themes; select a theme to highlight it,
      and select a point to open the concept.</p></div>
    <div class="map-tools">
      <div class="layout-toggle" role="group" aria-label="Color by"><span>Color by</span>
        <button type="button" data-color="theme" aria-pressed="${mapState.color === 'theme'}">Theme</button>
        <button type="button" data-color="level" aria-pressed="${mapState.color === 'level'}">Matryoshka level</button></div>
      <input type="search" class="map-search" id="map-q" placeholder="Highlight by words" autocomplete="off">
    </div>
  </div>
  ${mapState.color === 'level'
    ? `<div class="theme-legend" aria-label="Levels">${[1, 2, 3, 4].map(l =>
      `<span class="chip"><i class="dot" style="background:${LEVEL_COLORS[l]};width:${2 * LEVEL_RADIUS[l]}px;height:${2 * LEVEL_RADIUS[l]}px"></i>L${l} (dimensions ${LEVELS[l]})</span>`).join('')}</div>`
    : `<div class="theme-legend" role="group" aria-label="Themes">${site.themes.map(t =>
      `<button type="button" data-theme="${esc(t.name)}" aria-pressed="${mapState.theme === t.name}">${dot(t.name)}${esc(t.name)}</button>`).join('')}</div>`}
  ${data.hierarchy ? '<p class="note">Point at a concept to draw lines to its Matryoshka parent (black) and children (blue).</p>' : ''}
  <svg class="scatter" viewBox="0 0 ${W} ${H}" role="img" aria-label="Semantic map of ${esc(e.name)} concepts">
    <rect width="${W}" height="${H}" fill="#FFFFFF"></rect>
    <g class="edges"></g>
    ${data.concepts.slice().sort((a, b) => mapState.color === 'level' ? b.level - a.level : 0).map(c => `<circle data-dim="${c.dimension}" cx="${(P + c.x * (W - 2 * P)).toFixed(1)}" cy="${(P + (1 - c.y) * (H - 2 * P)).toFixed(1)}" r="${mapState.color === 'level' ? LEVEL_RADIUS[c.level] : 5}" fill="${mapState.color === 'level' ? LEVEL_COLORS[c.level] : THEME_COLORS[c.theme]}"></circle>`).join('')}
  </svg>`;
  const svg = app.querySelector('svg');
  const circles = [...svg.querySelectorAll('circle')];
  const highlight = () => {
    const active = mapState.theme || mapState.q.trim();
    for (const circle of circles) {
      const c = data.byDim.get(Number(circle.dataset.dim));
      const hit = (!mapState.theme || c.theme === mapState.theme) && (!mapState.q.trim() || matches(c, mapState.q));
      circle.classList.toggle('dim', Boolean(active) && !hit);
      circle.classList.toggle('hit', Boolean(mapState.q.trim()) && hit);
    }
  };
  const q = document.getElementById('map-q');
  q.value = mapState.q;
  q.addEventListener('input', () => { mapState.q = q.value; highlight(); });
  app.querySelector('.map-tools .layout-toggle').addEventListener('click', ev => {
    const button = ev.target.closest('button[data-color]');
    if (!button || button.dataset.color === mapState.color) return;
    mapState.color = button.dataset.color;
    mapState.theme = null;
    renderMap(emb, data);
  });
  const edges = svg.querySelector('.edges');
  const position = d => { const el = svg.querySelector(`circle[data-dim="${d}"]`); return [el.getAttribute('cx'), el.getAttribute('cy')]; };
  const drawEdges = c => {
    if (!data.hierarchy || !c) { edges.innerHTML = ''; return; }
    const [x, y] = position(c.dimension);
    const line = (d, cls) => { const [x2, y2] = position(d); return `<line class="${cls}" x1="${x}" y1="${y}" x2="${x2}" y2="${y2}"></line>`; };
    edges.innerHTML = c.children.map(([d]) => line(d, 'child')).join('') + (c.parent != null ? line(c.parent, 'parent') : '');
  };
  app.querySelector('.theme-legend').addEventListener('click', ev => {
    const button = ev.target.closest('button[data-theme]');
    if (!button) return;
    mapState.theme = mapState.theme === button.dataset.theme ? null : button.dataset.theme;
    for (const b of app.querySelectorAll('.theme-legend button')) b.setAttribute('aria-pressed', String(b.dataset.theme === mapState.theme));
    highlight();
  });
  svg.addEventListener('pointermove', ev => {
    const circle = ev.target.closest('circle');
    if (!circle) { hideTooltip(); drawEdges(null); return; }
    const c = data.byDim.get(Number(circle.dataset.dim));
    drawEdges(c);
    const family = c.children_total === undefined ? '' : `<br>${c.parent != null ? `Parent: ${esc(data.byDim.get(c.parent).label)}<br>` : ''}${c.children.length} ${c.children.length === 1 ? 'child' : 'children'}`;
    tooltip.innerHTML = `<strong>${esc(c.label)}</strong><br>Dimension ${c.dimension}, L${c.level}, test F1 ${f1(c.test_f1)}<br>${dot(c.theme)}${esc(c.theme)}${family}`;
    tooltip.hidden = false;
    placeTooltip(ev);
  });
  svg.addEventListener('pointerleave', () => { hideTooltip(); drawEdges(null); });
  svg.addEventListener('click', ev => {
    const circle = ev.target.closest('circle');
    if (circle) location.hash = `#${emb}/${circle.dataset.dim}`;
  });
  highlight();
}

function hideTooltip() { tooltip.hidden = true; }
function placeTooltip(ev) {
  const x = Math.min(ev.clientX + 14, window.innerWidth - tooltip.offsetWidth - 8);
  const y = Math.min(ev.clientY + 14, window.innerHeight - tooltip.offsetHeight - 8);
  tooltip.style.left = `${x}px`;
  tooltip.style.top = `${y}px`;
}
// Short hints (theme dots, activation share) appear at once, without the browser's title delay.
document.addEventListener('pointerover', ev => {
  const t = ev.target.closest('[data-tip]');
  if (!t) return;
  tooltip.textContent = t.dataset.tip;
  tooltip.hidden = false;
  placeTooltip(ev);
});
document.addEventListener('pointermove', ev => { if (ev.target.closest('[data-tip]')) placeTooltip(ev); });
document.addEventListener('pointerout', ev => { if (ev.target.closest('[data-tip]')) hideTooltip(); });

// Theme maps

function renderThemes(emb, data) {
  const e = embedding(emb);
  app.innerHTML = `
  <div class="view-head">
    <div><h1>Theme maps for ${esc(e.name)}</h1>
      <p>Every concept belongs to one of eight themes shared by AlphaEarth and TESSERA. Each map shows the theme's share of
      the activation of all interpreted concepts in each ${site.concept_map.grid_degrees}° cell with at least
      ${number.format(site.theme_map.min_location_years)} location-years.</p></div>
    <div class="legend"><span>Share of the cell</span>${ramp(site.theme_map.max[emb])}</div>
  </div>
  <div class="themes">${site.themes.map(t => {
    const s = t.summary[emb];
    return `<section class="theme-card">
      <h3>${dot(t.name)}${esc(t.name)}</h3>
      <p class="meta"><span>${number.format(s.concepts)} concepts</span><span>${number.format(s.faithful)} <span class="hint" data-tip="${faithfulTip()}">faithful</span></span>
        <span>${pct(s.activation_share)} of all activation</span></p>
      <img src="${t.maps[emb].src}" alt="World map of the ${esc(t.name)} theme" loading="lazy">
      <p class="note"><button type="button" class="button" data-theme="${esc(t.name)}">Browse these concepts</button></p>
    </section>`;
  }).join('')}</div>`;
  app.querySelector('.themes').addEventListener('click', ev => {
    const button = ev.target.closest('button[data-theme]');
    if (!button) return;
    Object.assign(state, { theme: button.dataset.theme, q: '', level: 'all', faithful: false, shown: PAGE });
    scrollMemory[emb] = 0;
    location.hash = `#${emb}`;
  });
}

// Router

async function render() {
  const hash = location.hash;
  const r = route();
  if (lastRoute && lastRoute.view === 'browse') scrollMemory[lastRoute.emb] = window.scrollY;
  lastRoute = r;
  renderHeader(r);
  hideTooltip();
  document.title = 'SAEarth concept explorer';
  try {
    const data = await load(r.emb);
    if (location.hash !== hash) return;
    if (r.view === 'raw') {
      const raw = await loadRaw();
      if (location.hash !== hash) return;
      renderRaw(data, raw, r.dim);
      if (r.dim !== null) return;
    } else if (r.view === 'concept') renderConcept(r.emb, data, r.dim);
    else if (r.view === 'map') renderMap(r.emb, data);
    else if (r.view === 'themes') renderThemes(r.emb, data);
    else renderBrowse(r.emb, data);
    window.scrollTo(0, r.view === 'browse' ? scrollMemory[r.emb] || 0 : 0);
  } catch (error) {
    app.innerHTML = `<p class="empty">The concept data could not be loaded (${esc(error.message)}).</p>`;
  }
}

document.getElementById('embedding-switch').addEventListener('click', ev => {
  const button = ev.target.closest('button[data-emb]');
  if (!button) return;
  const r = route();
  const suffix = r.view === 'map' ? '/map' : r.view === 'themes' ? '/themes' : r.view === 'raw' && button.dataset.emb === RAW_EMB ? '/raw' : '';
  state.shown = PAGE;
  scrollMemory[button.dataset.emb] = 0;
  location.hash = `#${button.dataset.emb}${suffix}`;
});

getJSON('data/site.json').then(s => {
  site = s;
  const [first, last] = site.imagery_years;
  document.getElementById('imagery-credit').textContent =
    `Contains modified Copernicus Sentinel data ${first === last ? first : `${first}–${last}`}.`;
  window.addEventListener('hashchange', render);
  render();
}).catch(error => {
  app.innerHTML = `<p class="empty">The site data could not be loaded (${esc(error.message)}).</p>`;
});
