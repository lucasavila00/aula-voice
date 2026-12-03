// The page of aula_voice.play: the grid player and the views (waveform, spectrogram, pitch, level, difference).
// It needs DSP (play_dsp.js). Nothing is loaded at page load: a file is fetched and decoded once, when it is
// played or shown, and kept in a cache. Each view is computed only when it is shown.
(() => {
  const WH = 64, SH = 240;            // the heights of the waveform and of the spectrogram, in pixels
  const DIFF_DB = 30;                 // the color range of the difference: -30 to +30 dB
  const LEVEL_MIN = -80;              // the bottom of the level curve, in dBFS
  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => [...el.querySelectorAll(s)];
  const buttons = $$('button[data-src]');
  const bySrc = new Map(buttons.map(b => [b.dataset.src, b]));
  const nameOf = src => bySrc.get(src).dataset.name;

  // ---- Decoded files: one buffer for each file, in a cache. ----
  const cache = new Map();
  function load(src) {
    if (!cache.has(src)) {
      const b = bySrc.get(src);
      b.classList.add('loading');
      const rate = +b.dataset.rate || 48000;
      const p = fetch(src).then(r => {
        if (!r.ok) throw new Error(`${src}: HTTP ${r.status}`);
        return r.arrayBuffer();
      }).then(data => new OfflineAudioContext(1, 1, rate).decodeAudioData(data)).then(buf => {
        const x = new Float32Array(buf.length);
        for (let c = 0; c < buf.numberOfChannels; c++) {
          const ch = buf.getChannelData(c);
          for (let i = 0; i < x.length; i++) x[i] += ch[i] / buf.numberOfChannels;
        }
        b.classList.remove('loading');
        return { src, buf, x, sr: buf.sampleRate, dur: buf.duration };
      });
      p.catch(err => { b.classList.remove('loading'); b.classList.add('bad'); b.title = String(err); cache.delete(src); });
      cache.set(src, p);
    }
    return cache.get(src);
  }
  const spec = f => f.spec || (f.spec = DSP.stft(f.x, f.sr));
  const pitch = f => f.pitch || (f.pitch = DSP.pitch(f.x, f.sr));
  const level = f => f.level || (f.level = DSP.rms(f.x, f.sr));
  const done = new Map();             // src -> the decoded file, once it is loaded
  const ready = src => load(src).then(f => (done.set(src, f), f));

  // ---- Playback: Web Audio, one sound at a time. ----
  let ctx = null;
  const st = { src: null, node: null, playing: false, offset: 0, t0: 0, paused: 0 };
  function pos() {
    if (!st.src) return 0;
    if (!st.playing) return st.paused;
    const f = done.get(st.src);
    return Math.min(f ? f.dur : Infinity, st.offset + ctx.currentTime - st.t0);
  }
  function halt() {
    if (st.node) { st.node.onended = null; try { st.node.stop(); } catch (e) { /* not started */ } }
    st.node = null;
  }
  function pause() {
    if (st.playing) st.paused = pos();
    halt();
    st.playing = false;
    mark();
  }
  async function play(src, from = 0) {
    ctx = ctx || new AudioContext();
    if (ctx.state === 'suspended') ctx.resume();
    const want = Symbol();
    play.want = want;
    const f = await ready(src);
    if (play.want !== want) return;   // a later click won
    halt();
    const node = ctx.createBufferSource();
    node.buffer = f.buf;
    node.connect(ctx.destination);
    const offset = Math.max(0, Math.min(from, f.dur - 0.001));
    node.start(0, offset);
    node.onended = () => { if (st.node === node) { st.playing = false; st.paused = 0; st.node = null; mark(); } };
    Object.assign(st, { src, node, playing: true, offset, t0: ctx.currentTime });
    if (!selected.length && focus !== src) { focus = src; build(); }
    mark();
    tick();
  }
  function mark() {
    buttons.forEach(b => b.classList.toggle('on', st.playing && b.dataset.src === st.src));
    $$('tr.current').forEach(r => r.classList.remove('current'));
    if (st.src) bySrc.get(st.src).closest('tr').classList.add('current');
    overAll();
  }
  function tick() {
    overAll();
    if (st.playing) requestAnimationFrame(tick);
  }

  // ---- Selection and the stack of views. ----
  let selected = [];                  // the selected files, in the order of selection: A, B, ...
  let focus = null;                   // the file shown when nothing is selected: the last played
  const opt = { f0: true, level: false, diff: true };
  const view = { t0: 0, t1: null };   // the shown time range; t1 null means the end of the longest file
  let cursor = null;                  // { t, f, entry } under the mouse
  let entries = [];
  const stackEl = $('#stack');

  function select(srcs, on) {
    selected = on ? [...selected, ...srcs.filter(s => !selected.includes(s))] : selected.filter(s => !srcs.includes(s));
    $$('input.sel').forEach(c => { c.checked = selected.includes(c.closest('td').querySelector('button').dataset.src); });
    $$('td.selected').forEach(td => td.classList.remove('selected'));
    selected.forEach(s => bySrc.get(s).closest('td').classList.add('selected'));
    build();
  }
  const toggleGroup = srcs => select(srcs, !srcs.every(s => selected.includes(s)));

  function tMax() {
    const durs = entries.map(e => e.files.map(f => f.dur)).flat();
    return durs.length ? Math.max(...durs) : 1;
  }
  function range() {
    const end = tMax(), t1 = view.t1 === null ? end : Math.min(view.t1, end);
    return [Math.min(view.t0, t1 - 0.01), t1];
  }

  function build() {
    const srcs = selected.length ? selected : focus ? [focus] : [];
    const kinds = srcs.map(s => ({ kind: 'file', srcs: [s] }));
    if (opt.diff && srcs.length >= 2) kinds.push({ kind: 'diff', srcs: srcs.slice(0, 2) });
    const key = JSON.stringify(kinds);
    if (key === build.key) return;
    build.key = key;
    stackEl.textContent = '';
    entries = kinds.map((k, i) => {
      const el = document.createElement('div');
      el.className = 'entry';
      const tag = k.kind === 'diff' ? 'B &minus; A' : srcs.length >= 2 && i < 2 ? 'AB'[i] : '';
      const label = k.kind === 'diff'
        ? `difference: <b>B</b> ${esc(nameOf(k.srcs[1]))} &minus; <b>A</b> ${esc(nameOf(k.srcs[0]))} (dB, aligned at time 0)`
        : esc(nameOf(k.srcs[0]));
      el.innerHTML = `<div class=label>${tag ? `<b class=tag>${tag}</b> ` : ''}${label} <span class=at></span></div>
        <div class=box><canvas class=base></canvas><canvas class=over></canvas></div>`;
      stackEl.appendChild(el);
      const e = { ...k, el, base: $('canvas.base', el), over: $('canvas.over', el), at: $('.at', el), files: [] };
      e.top = k.kind === 'diff' ? 0 : WH;
      hook(e);
      return e;
    });
    $('#empty').hidden = entries.length > 0;
    entries.forEach(e => Promise.all(e.srcs.map(ready)).then(files => { e.files = files; drawAll(); })
      .catch(err => { e.at.textContent = String(err); }));
    drawAll();
  }
  const esc = s => s.replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

  // ---- Drawing. The base canvas holds the waveform and the spectrogram; the overlay the lines on top. ----
  const MAGMA = lut(['#000004', '#3b0f70', '#8c2981', '#de4968', '#fe9f6d', '#fcfdbf']);
  const RDBU = lut(['#2166ac', '#92c5de', '#f7f7f7', '#f4a582', '#b2182b']);
  function lut(stops) {
    const rgb = stops.map(h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16)));
    const out = new Uint8Array(256 * 3);
    for (let i = 0; i < 256; i++) {
      const p = i / 255 * (rgb.length - 1), k = Math.min(rgb.length - 2, Math.floor(p)), u = p - k;
      for (let c = 0; c < 3; c++) out[i * 3 + c] = Math.round(rgb[k][c] * (1 - u) + rgb[k + 1][c] * u);
    }
    return out;
  }
  const width = () => Math.max(300, Math.floor(stackEl.clientWidth));
  let pending = false;
  function drawAll() {
    if (pending) return;
    pending = true;
    requestAnimationFrame(() => {
      pending = false;
      const [t0, t1] = range();
      $('#range').textContent = `${t0.toFixed(2)}-${t1.toFixed(2)} s`;
      entries.forEach(drawBase);
      overAll();
    });
  }
  function drawBase(e) {
    const W = width(), H = e.top + SH;
    for (const c of [e.base, e.over]) { if (c.width !== W) c.width = W; if (c.height !== H) c.height = H; }
    const g = e.base.getContext('2d');
    g.fillStyle = '#fff';
    g.fillRect(0, 0, W, H);
    if (e.files.length < e.srcs.length) { g.fillStyle = '#999'; g.fillText('loading...', 8, 16); return; }
    const [t0, t1] = range(), tx = x => t0 + (x + 0.5) / W * (t1 - t0);
    if (e.kind === 'file') {
      const f = e.files[0];
      wave(g, f, W, t0, t1);
      if (opt.level) curve(g, level(f), W, t0, t1);
    }
    const img = g.createImageData(W, SH), px = img.data;
    // For each spectrogram: the frame of each column and the bin of each row (-1: none).
    const maps = e.files.map(spec).map(s => {
      const cols = new Int32Array(W), rows = new Int32Array(SH);
      for (let x = 0; x < W; x++) { const k = Math.round(tx(x) / s.dt); cols[x] = k < s.frames ? k : -1; }
      for (let y = 0; y < SH; y++) { const b = Math.round(DSP.yToFreq((y + 0.5) / SH) / s.df); rows[y] = b < s.bins ? b : -1; }
      return { s, cols, rows };
    });
    const value = (m, x, y) => (m.cols[x] < 0 || m.rows[y] < 0 ? null : m.s.db[m.cols[x] * m.s.bins + m.rows[y]]);
    const put = (o, lutArr, u) => {
      const i = Math.max(0, Math.min(255, Math.round(u * 255))) * 3;
      px[o] = lutArr[i]; px[o + 1] = lutArr[i + 1]; px[o + 2] = lutArr[i + 2]; px[o + 3] = 255;
    };
    const grey = (o, v) => { px[o] = px[o + 1] = px[o + 2] = v; px[o + 3] = 255; };
    for (let y = 0; y < SH; y++) {
      for (let x = 0; x < W; x++) {
        const o = (y * W + x) * 4, a = value(maps[0], x, y);
        if (e.kind === 'file') {
          if (a === null) grey(o, 230); else put(o, MAGMA, (a - DSP.DB_MIN) / (DSP.DB_MAX - DSP.DB_MIN));
          continue;
        }
        const b = value(maps[1], x, y);
        if (a === null || b === null) grey(o, 230);
        else if (Math.max(a, b) < DSP.DB_MIN + 10) grey(o, 200);
        else put(o, RDBU, (b - a + DIFF_DB) / (2 * DIFF_DB));
      }
    }
    g.putImageData(img, 0, e.top);
    // The frequency axis.
    g.font = '10px sans-serif';
    for (const f of [50, 100, 200, 500, 1000, 2000, 5000, 10000]) {
      const y = e.top + DSP.freqToY(f) * SH;
      g.fillStyle = 'rgba(255,255,255,0.5)';
      g.fillRect(0, y, 6, 1);
      g.fillStyle = e.kind === 'diff' ? '#000' : '#fff';
      g.fillText(f >= 1000 ? `${f / 1000}k` : String(f), 8, y + 3);
    }
  }
  function wave(g, f, W, t0, t1) {
    const mid = WH / 2, x = f.x;
    g.fillStyle = '#f4f6fa';
    g.fillRect(0, 0, W, WH);
    g.fillStyle = '#357';
    for (let px = 0; px < W; px++) {
      const a = Math.floor((t0 + px / W * (t1 - t0)) * f.sr), b = Math.max(a + 1, Math.floor((t0 + (px + 1) / W * (t1 - t0)) * f.sr));
      if (a >= x.length || b <= 0) continue;
      let lo = 1, hi = -1;
      for (let i = Math.max(0, a); i < Math.min(b, x.length); i++) { if (x[i] < lo) lo = x[i]; if (x[i] > hi) hi = x[i]; }
      g.fillRect(px, mid - hi * mid, 1, Math.max(1, (hi - lo) * mid));
    }
    // The time axis.
    g.fillStyle = '#666';
    g.font = '10px sans-serif';
    const step = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 30, 60].find(s => (t1 - t0) / s <= 12) || 120;
    for (let t = Math.ceil(t0 / step) * step; t <= t1; t += step) {
      const px = (t - t0) / (t1 - t0) * W;
      g.fillRect(px, WH - 4, 1, 4);
      g.fillText(`${+t.toFixed(3)}s`, px + 2, WH - 2);
    }
  }
  function curve(g, s, W, t0, t1) {
    g.strokeStyle = '#e67e00';
    g.lineWidth = 1.5;
    g.beginPath();
    for (let px = 0; px < W; px++) {
      const v = DSP.seriesAt(s.db, s.dt, t0 + px / W * (t1 - t0));
      if (v === null) break;
      const y = WH * (1 - (Math.max(LEVEL_MIN, v) - LEVEL_MIN) / -LEVEL_MIN);
      px ? g.lineTo(px, y) : g.moveTo(px, y);
    }
    g.stroke();
  }
  function overAll() { entries.forEach(drawOver); readout(); }
  function drawOver(e) {
    const g = e.over.getContext('2d'), W = e.over.width, H = e.over.height;
    g.clearRect(0, 0, W, H);
    if (e.files.length < e.srcs.length) return;
    const [t0, t1] = range(), X = t => (t - t0) / (t1 - t0) * W;
    if (opt.f0 && e.kind === 'file') {
      const p = pitch(e.files[0]);
      for (const [color, lw] of [['#000', 4], ['#0ff', 2]]) {
        g.strokeStyle = color; g.lineWidth = lw; g.beginPath();
        let on = false;
        const k0 = Math.max(0, Math.floor(t0 / p.dt)), k1 = Math.min(p.f0.length - 1, Math.ceil(t1 / p.dt));
        for (let k = k0; k <= k1; k++) {
          const f = p.f0[k];
          if (!f) { on = false; continue; }
          const x = X(k * p.dt), y = e.top + DSP.freqToY(f) * SH;
          on ? g.lineTo(x, y) : g.moveTo(x, y);
          on = true;
        }
        g.stroke();
      }
    }
    if (cursor) {
      g.fillStyle = 'rgba(0,200,0,0.9)';
      g.fillRect(Math.round(X(cursor.t)), 0, 1, H);
      if (cursor.entry === e && cursor.f) g.fillRect(0, Math.round(e.top + DSP.freqToY(cursor.f) * SH), W, 1);
    }
    if (st.src && e.srcs.includes(st.src)) {
      g.fillStyle = st.playing ? '#f00' : 'rgba(255,0,0,0.5)';
      g.fillRect(Math.round(X(pos())), 0, 2, H);
    }
  }
  function readout() {
    const r = $('#readout');
    if (!cursor) { r.textContent = ''; entries.forEach(e => { e.at.textContent = ''; }); return; }
    const parts = [`t ${cursor.t.toFixed(3)} s`];
    if (cursor.f) parts.push(`f ${cursor.f.toFixed(0)} Hz`);
    entries.forEach(e => {
      if (e.files.length < e.srcs.length) return;
      const bits = [];
      const v = cursor.f ? e.files.map(f => DSP.stftAt(spec(f), cursor.t, cursor.f)) : [];
      if (e.kind === 'diff') {
        if (v.length && v[0] !== null && v[1] !== null) bits.push(`B-A ${(v[1] - v[0]).toFixed(1)} dB`);
      } else {
        const f = e.files[0];
        if (v.length && v[0] !== null) bits.push(`${v[0].toFixed(1)} dB at ${cursor.f.toFixed(0)} Hz`);
        if (opt.level) {
          const l = DSP.seriesAt(level(f).db, level(f).dt, cursor.t);
          if (l !== null) bits.push(`level ${l.toFixed(1)} dBFS`);
        }
        if (opt.f0) {
          const p = pitch(f), f0 = DSP.seriesAt(p.f0, p.dt, cursor.t);
          if (f0 !== null) bits.push(f0 ? `F0 ${f0.toFixed(1)} Hz` : 'F0 -');
        }
      }
      e.at.textContent = bits.length ? `| ${bits.join(', ')}` : '';
      if (cursor.entry === e) parts.push(...bits);
    });
    r.textContent = parts.join(' | ');
  }

  // ---- Mouse on the views: hover, click or drag to play from a time, wheel to zoom. ----
  let drag = null;
  function at(e, ev) {
    const rect = e.over.getBoundingClientRect(), x = ev.clientX - rect.left, y = ev.clientY - rect.top;
    const [t0, t1] = range();
    const t = Math.max(0, t0 + x / rect.width * (t1 - t0));
    const f = y >= e.top ? DSP.yToFreq((y - e.top) / SH) : null;
    return { t, f, entry: e };
  }
  function seek(e, t) {
    const src = e.kind === 'diff' ? e.srcs[1] : e.srcs[0];
    play(src, t);
  }
  function hook(e) {
    e.over.addEventListener('mousemove', ev => {
      cursor = at(e, ev);
      if (drag && drag.e === e && performance.now() - drag.last > 80) { drag.last = performance.now(); seek(e, cursor.t); }
      overAll();
    });
    e.over.addEventListener('mouseleave', () => { cursor = null; overAll(); });
    e.over.addEventListener('mousedown', ev => {
      if (ev.button !== 0) return;
      ev.preventDefault();
      drag = { e, last: performance.now() };
      seek(e, at(e, ev).t);
    });
    e.over.addEventListener('wheel', ev => {
      ev.preventDefault();
      const [t0, t1] = range(), end = tMax(), span = t1 - t0;
      const rect = e.over.getBoundingClientRect(), u = (ev.clientX - rect.left) / rect.width;
      let a, b;
      if (ev.shiftKey || Math.abs(ev.deltaX) > Math.abs(ev.deltaY)) {
        const d = (ev.shiftKey ? ev.deltaY : ev.deltaX) / rect.width * span;
        a = t0 + d; b = t1 + d;
      } else {
        const s = Math.max(0.02, Math.min(end, span * Math.exp(ev.deltaY * 0.002))), c = t0 + u * span;
        a = c - u * s; b = a + s;
      }
      if (a < 0) { b -= a; a = 0; }
      if (b > end) { a = Math.max(0, a - (b - end)); b = end; }
      view.t0 = a; view.t1 = b >= end - 1e-9 ? null : b;
      zoom.value = String(Math.round(100 * (1 - (b - a) / end)));
      drawAll();
    }, { passive: false });
  }
  window.addEventListener('mouseup', () => { drag = null; });

  // ---- Controls. ----
  const zoom = $('#zoom');
  zoom.addEventListener('input', () => {
    const end = tMax(), [t0, t1] = range(), c = (t0 + t1) / 2;
    const s = Math.max(0.02, end * (1 - zoom.value / 100));
    view.t0 = Math.max(0, Math.min(end - s, c - s / 2));
    view.t1 = view.t0 + s >= end - 1e-9 ? null : view.t0 + s;
    drawAll();
  });
  $('#reset').onclick = () => { view.t0 = 0; view.t1 = null; zoom.value = '0'; drawAll(); };
  $('#clear').onclick = () => select(selected, false);
  for (const k of ['f0', 'level', 'diff']) {
    const box = $(`#opt-${k}`);
    box.checked = opt[k];
    box.onchange = () => { opt[k] = box.checked; if (k === 'diff') build(); drawAll(); };
  }
  window.addEventListener('resize', drawAll);

  // ---- The grid. ----
  buttons.forEach(b => b.onclick = () => {
    b.blur();
    if (st.src === b.dataset.src && st.playing) pause(); else play(b.dataset.src, 0);
  });
  $$('input.sel').forEach(c => c.onchange = () => select([c.closest('td').querySelector('button').dataset.src], c.checked));
  $$('th.item').forEach(th => th.onclick = () => toggleGroup($$('button[data-src]', th.closest('tr')).map(b => b.dataset.src)));
  $$('th.variant').forEach(th => th.onclick = () => {
    const n = +th.dataset.col;
    toggleGroup($$('tr').map(r => r.children[n] && r.children[n].querySelector('button[data-src]')).filter(Boolean)
      .map(b => b.dataset.src));
  });

  // ---- Keys. ----
  document.addEventListener('keydown', ev => {
    if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
    const k = ev.key.toLowerCase();
    if (k === ' ') {
      ev.preventDefault();
      if (st.playing) pause();
      else if (st.src) {
        const f = done.get(st.src);
        play(st.src, f && st.paused >= f.dur - 0.01 ? 0 : st.paused);
      } else if (entries.length) play(entries[0].srcs[0], 0);
      return;
    }
    if (k === 'escape') { pause(); return; }
    if ((k === 'a' || k === 'b') && selected.length >= 2) { play(selected[k === 'a' ? 0 : 1], pos()); return; }
    const n = +ev.key;
    if (!(n >= 1 && n <= 9)) return;
    const row = st.src ? bySrc.get(st.src).closest('tr') : $('tr:has(button[data-src])');
    const b = row && row.children[n] && row.children[n].querySelector('button[data-src]');
    if (b) play(b.dataset.src, 0);
  });
  document.addEventListener('keyup', ev => { if (ev.key === ' ') ev.preventDefault(); });
  build();
})();
