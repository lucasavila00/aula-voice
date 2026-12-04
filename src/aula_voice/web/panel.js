// The player panel: one shared component of the listening page (aula_voice.listen) and the folder page
// (aula_voice.play). It plays one sound at a time (Web Audio) and shows the views of the files that the page
// gives it: waveform, spectrogram, pitch (F0) and level (RMS) curves, a playhead, and with 2 files a
// difference spectrogram. It needs DSP (dsp.js). The page makes the HTML of the panel (aula_voice.panel)
// and calls Panel.create(root, options); then it calls show() and play(). Nothing is loaded at page load:
// a file is fetched and decoded once, when it is played or shown, and kept in a cache.
const Panel = (() => {
  const WH = 64, SH = 240;            // the heights of the waveform and of the spectrogram, in pixels
  const DIFF_DB = 30;                 // the color range of the difference: -30 to +30 dB
  const LEVEL_MIN = -80;              // the bottom of the level curve, in dBFS
  const MARGIN = 32;                  // the margin around a view that takes the pointer (as .hit in panel.css)
  const $ = (s, el = document) => el.querySelector(s);
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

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

  // options: loop (a sound plays again from its start at its end), rate (the decode rate when the page does
  // not give one), onLoad(src, state) with state 'loading', 'done' or 'bad', and onChange(state) after each
  // change of the playback.
  function create(root, options = {}) {
    const { loop = false, rate: defaultRate = 48000, onLoad = () => {}, onChange = () => {} } = options;
    const stackEl = $('.stack', root), titleEl = $('.panel-title', root);
    const names = new Map();            // src -> the name of the file
    const rates = new Map();            // src -> its sample rate, if the page knows it

    // ---- Decoded files: one buffer for each file, in a cache. ----
    const cache = new Map();
    const done = new Map();             // src -> the decoded file, once it is loaded
    function load(src) {
      if (!cache.has(src)) {
        onLoad(src, 'loading');
        const p = fetch(src).then(r => {
          if (!r.ok) throw new Error(`${src}: HTTP ${r.status}`);
          return r.arrayBuffer();
        }).then(data => new OfflineAudioContext(1, 1, rates.get(src) || defaultRate).decodeAudioData(data)).then(buf => {
          const x = new Float32Array(buf.length);
          for (let c = 0; c < buf.numberOfChannels; c++) {
            const ch = buf.getChannelData(c);
            for (let i = 0; i < x.length; i++) x[i] += ch[i] / buf.numberOfChannels;
          }
          const f = { src, buf, x, sr: buf.sampleRate, dur: buf.duration };
          done.set(src, f);
          onLoad(src, 'done');
          return f;
        });
        p.catch(err => { cache.delete(src); onLoad(src, 'bad', err); });
        cache.set(src, p);
      }
      return cache.get(src);
    }
    const spec = f => f.spec || (f.spec = DSP.stft(f.x, f.sr));
    const pitch = f => f.pitch || (f.pitch = DSP.pitch(f.x, f.sr));
    const level = f => f.level || (f.level = DSP.rms(f.x, f.sr));

    // ---- Playback: Web Audio, one sound at a time. ----
    let ctx = null;
    // held: the user paused or stopped (not the end of the sound); then a new sample does not start by itself.
    const st = { src: null, node: null, filters: [], playing: false, offset: 0, t0: 0, paused: 0, box: null, held: false };
    function pos() {
      if (!st.src) return 0;
      if (!st.playing) return st.paused;
      const f = done.get(st.src), t = st.offset + ctx.currentTime - st.t0, b = st.box;
      if (!f) return t;
      if (b) return t < b.t1 ? t : b.t0 + (t - b.t0) % (b.t1 - b.t0);
      return loop ? t % f.dur : Math.min(f.dur, t);
    }
    function halt() {
      if (st.node) { st.node.onended = null; try { st.node.stop(); } catch (e) { /* not started */ } st.node.disconnect(); }
      st.filters.flat().forEach(n => n.disconnect());
      st.node = null;
      st.filters = [];
    }
    function pause() {
      play.want = null;
      if (st.playing) st.paused = pos();
      halt();
      st.playing = false;
      st.held = true;
      changed();
    }
    // Stop, and go back to the start: of the file, or of the box.
    function stop() {
      pause();
      st.paused = box && box.src === st.src ? box.t0 : 0;
      changed();
    }
    // Play on from where it paused (from the start at the end), or play the first file of the views.
    function toggle() {
      const s = state();
      if (s.playing) pause();
      else if (s.src) play(s.src, s.dur && s.pos >= s.dur - 0.01 ? 0 : s.pos);
      else if (entries.length) play(entries[0].srcs[0], 0);
    }
    // The source, through the filters of the box (paths in parallel, biquads in series) to the speakers.
    function route(node, sr) {
      const paths = box ? DSP.bandFilters(box.f0, box.f1, mode(), sr) : [];
      if (!paths.length) { node.connect(ctx.destination); return []; }
      return paths.map(path => {
        const nodes = path.map(({ type, frequency }) => {
          const q = ctx.createBiquadFilter();
          q.type = type;
          q.frequency.value = frequency;
          q.Q.value = Math.SQRT1_2;
          return q;
        });
        nodes.reduce((a, b) => (a.connect(b), b), node).connect(ctx.destination);
        return nodes;
      });
    }
    // from: a time in seconds, or a function of the decoded file that gives the time. The old sound plays on
    // until the new file is decoded, so a switch has no gap of silence. With a box on this file, the sound
    // loops over the time span of the box and plays through the filters of its band.
    // keep(t, old, now): how the page keeps the play position when it changes the sample (t: seconds in the old
    // decoded file; it gives seconds in the new one). The box keeps its time edges by the same rule, clamped to
    // the new file, and its band in Hz. Without keep, a new sample clears the box.
    // start false: get the file and show it at the kept position, and do not play (see open).
    let carry = null;                   // { src, keep } of the play that waits for its file
    async function play(src, from = 0, keep = null, start = true) {
      carry = keep && st.src && st.src !== src ? { src, keep, from: st.src } : null;
      if (start) {
        ctx = ctx || new AudioContext();
        if (ctx.state === 'suspended') ctx.resume();
      }
      const want = Symbol();
      play.want = want;
      play.busy = true;
      const f = await load(src).finally(() => { if (play.want === want) play.busy = false; });
      if (play.want !== want) return;   // a later click won
      if (box && box.src !== src) setBox(carry && carry.src === src ? moved(box, carry.keep, f) : null);
      // The zoom of the view carries over by the same rule. Another sample without the rule keeps the same
      // seconds: the zoom holds still, at the same position and size.
      if (st.src !== src && view) {
        const old = carry && carry.src === src && done.get(carry.from);
        const clamp = t => Math.max(0, Math.min(f.dur, t));
        const keep = old ? (t => carry.keep(t, old, f)) : (t => t);
        const a = clamp(keep(view.t0));
        setView(a, Math.max(a + MIN_VIEW, clamp(keep(view.t1))), f.dur);
      }
      carry = null;
      if (!start) {
        let t = typeof from === 'function' ? from(f) : from;
        if (box && !(t >= box.t0 && t < box.t1)) t = box.t0;
        halt();
        Object.assign(st, { src, playing: false, paused: Math.max(0, Math.min(t || 0, f.dur)), held: true });
        changed();
        return;
      }
      halt();
      const node = ctx.createBufferSource();
      node.buffer = f.buf;
      let t = typeof from === 'function' ? from(f) : from;
      if (box) {
        node.loop = true;
        node.loopStart = box.t0;
        node.loopEnd = box.t1;
        if (!(t >= box.t0 && t < box.t1)) t = box.t0;
      } else {
        node.loop = loop;
      }
      const filters = route(node, f.sr);
      const offset = Math.max(0, Math.min(t || 0, f.dur - 0.001));
      node.start(0, offset);
      node.onended = () => { if (st.node === node) { st.playing = false; st.paused = 0; halt(); changed(); } };
      Object.assign(st, { src, node, filters, playing: true, held: false, offset, t0: ctx.currentTime, box: box && { ...box } });
      changed();
      tick();
    }
    // A click of the page on a sample: it plays, unless the user paused or stopped; then the panel shows the new
    // sample at the kept position (and the kept box) and waits for Play.
    function open(src, from = 0, keep = null) {
      return play(src, from, keep, !(st.src && st.held));
    }
    function state() {
      const f = st.src && done.get(st.src);
      return { src: st.src, playing: st.playing, held: st.held, pos: pos(), dur: f ? f.dur : null };
    }
    function changed() {
      const s = state(), b = $('.play-pause', root);
      b.innerHTML = s.playing ? '&#10073;&#10073; Pause' : '&#9654; Play';
      b.setAttribute('aria-label', s.playing ? 'Pause' : 'Play');
      b.classList.toggle('on', s.playing);
      onChange(s);
      overAll();
    }
    // One animation loop at most: each play calls tick, so a new call cancels the loop that runs. Before, every
    // seek started one more loop, and many clicks on the timeline made the page slow.
    let frame = 0;
    function tick() {
      cancelAnimationFrame(frame);
      frame = 0;
      page();
      overAll();
      if (st.playing) frame = requestAnimationFrame(tick);
    }
    // When the playhead leaves a zoomed view, the view goes to the page that has it (not while the bar is dragged).
    function page() {
      if (!st.playing || !view || bar.drag || !entries.some(e => e.srcs.includes(st.src))) return;
      const p = pos(), [a, b] = range();
      if (p >= a && p <= b) return;
      setView(p, p + (b - a));
    }

    // ---- The box: a time span that loops and a band that plays (or is cut). ----
    let box = null;                     // { src, t0, t1, f0, f1 } or null
    const mode = () => ($('.opt-remove', root) && $('.opt-remove', root).checked ? 'remove' : 'keep');
    const hz = f => `${Math.round(f)}`;
    function setBox(b) {
      box = b;
      const text = $('.selection', root), reset = $('.reset-box', root);
      if (text) {
        text.textContent = b ? `loop ${b.t0.toFixed(3)}–${b.t1.toFixed(3)} s, band ${hz(b.f0)}–${hz(b.f1)} Hz`
          + (DSP.bandFilters(b.f0, b.f1, 'keep', 48000).length ? (mode() === 'remove' ? ' (cut)' : '') : ' (no filter)') : '';
      }
      if (reset) reset.disabled = !b;
      overAll();
    }
    // The box on the new file now: its time edges by the rule of the play position, clamped to the file, or null
    // if less than 10 ms of it is left.
    function moved(b, keep, now) {
      const old = done.get(b.src), clamp = t => Math.max(0, Math.min(now.dur, t));
      const t0 = clamp(keep(b.t0, old, now)), t1 = clamp(keep(b.t1, old, now));
      return t1 - t0 < 0.01 ? null : { ...b, src: now.src, t0, t1 };
    }
    // Play the box from its start, or play on without it.
    function applyBox() {
      if (box) play(box.src, box.t0);
      else if (st.playing) play(st.src, pos());
    }
    // Clears the box; false if there was none.
    function clearBox() {
      if (!box) return false;
      setBox(null);
      if (st.playing) play(st.src, pos());
      return true;
    }

    // ---- The stack of views. ----
    const opt = { f0: true, level: false, diff: true };
    let cursor = null;                  // { t, f, entry } under the mouse
    let entries = [];
    let shown = [];

    function tMax() {
      const durs = entries.map(e => e.files.map(f => f.dur)).flat();
      return durs.length ? Math.max(...durs) : 1;
    }
    // ---- The time range that the views show: all of the longest file, or the part that the zoom bar gives. ----
    const MIN_VIEW = 0.05;              // the shortest range, in seconds
    let view = null;                    // null: all; else { t0, t1 } in seconds
    function range() {
      const end = tMax();
      if (!view) return [0, end];
      const t1 = Math.min(view.t1, end);
      return [Math.max(0, Math.min(view.t0, t1 - MIN_VIEW)), t1];
    }
    // Show t0 to t1 (moved inside 0 to end, the width kept); all of it means no zoom.
    function setView(t0, t1, end = tMax()) {
      const w = Math.max(MIN_VIEW, Math.min(end, t1 - t0)), a = Math.max(0, Math.min(end - w, t0));
      view = a <= 1e-9 && a + w >= end - 1e-9 ? null : { t0: a, t1: a + w };
      drawAll();
    }

    // items: [{ src, name, rate }] in order (A, B, ...); title: the text above the views.
    function show(items, title) {
      items.forEach(it => { names.set(it.src, it.name || it.src); if (it.rate) rates.set(it.src, +it.rate); });
      shown = items.map(it => it.src);
      // Another sample: the box goes, unless a play that waits for its file carries it over.
      if (box && !shown.includes(box.src) && !(carry && shown.includes(carry.src))) {
        setBox(null);
        if (st.playing && !play.busy) play(st.src, pos());
      }
      if (titleEl) titleEl.textContent = title || (items.length === 1 ? names.get(items[0].src) : items.length ? `${items.length} files` : '');
      build();
    }
    function build() {
      const srcs = shown, diffOn = opt.diff && !!$('.opt-diff', root);
      const kinds = srcs.map(s => ({ kind: 'file', srcs: [s] }));
      if (diffOn && srcs.length >= 2) kinds.push({ kind: 'diff', srcs: srcs.slice(0, 2) });
      const key = JSON.stringify(kinds);
      if (key === build.key) return;
      build.key = key;
      stackEl.textContent = '';
      entries = kinds.map((k, i) => {
        const el = document.createElement('div');
        el.className = 'entry';
        const tag = k.kind === 'diff' ? 'B &minus; A' : srcs.length >= 2 && i < 2 ? 'AB'[i] : '';
        const label = k.kind === 'diff'
          ? `difference: <b>B</b> ${esc(names.get(k.srcs[1]))} &minus; <b>A</b> ${esc(names.get(k.srcs[0]))} (dB, aligned at time 0)`
          : srcs.length >= 2 ? esc(names.get(k.srcs[0])) : '';
        el.innerHTML = `<div class=label>${tag ? `<b class=tag>${tag}</b> ` : ''}${label} <span class=at></span></div>
          <div class=hit><div class=box><canvas class=base></canvas><canvas class=over></canvas></div></div>`;
        stackEl.appendChild(el);
        const e = { ...k, el, hit: $('.hit', el), base: $('canvas.base', el), over: $('canvas.over', el), at: $('.at', el), files: [] };
        e.top = k.kind === 'diff' ? 0 : WH;
        hook(e);
        return e;
      });
      $('.empty', root).hidden = entries.length > 0;
      entries.forEach(e => Promise.all(e.srcs.map(load)).then(files => { e.files = files; drawAll(); })
        .catch(err => { e.at.textContent = String(err); }));
      drawAll();
    }

    // ---- Drawing. The base canvas holds the waveform and the spectrogram; the overlay the lines on top. ----
    const width = () => Math.max(300, Math.floor(stackEl.clientWidth) - 2 * MARGIN);
    let pending = false;
    function drawAll() {
      if (pending) return;
      pending = true;
      requestAnimationFrame(() => {
        pending = false;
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
    function overAll() {
      entries.forEach(drawOver);
      drawBar();
      readout();
      const s = state();
      $('.time', root).textContent = `${s.pos.toFixed(2)} / ${(s.dur || 0).toFixed(2)} s`;
    }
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
      if (box && e.kind === 'file' && e.srcs[0] === box.src) {
        const r = boxRect(e);
        g.fillStyle = 'rgba(0,0,0,0.55)';
        g.fillRect(0, e.top, r.x0, SH);
        g.fillRect(r.x1, e.top, W - r.x1, SH);
        g.fillRect(r.x0, e.top, r.x1 - r.x0, r.y0 - e.top);
        g.fillRect(r.x0, r.y1, r.x1 - r.x0, e.top + SH - r.y1);
        g.strokeStyle = '#ff0';
        g.lineWidth = 1;
        g.strokeRect(r.x0 + 0.5, r.y0 + 0.5, r.x1 - r.x0 - 1, r.y1 - r.y0 - 1);
        // The corner handles.
        g.fillStyle = '#ff0';
        g.strokeStyle = '#000';
        for (const [x, y] of corners(e)) {
          g.fillRect(x - HANDLE / 2, y - HANDLE / 2, HANDLE, HANDLE);
          g.strokeRect(x - HANDLE / 2 + 0.5, y - HANDLE / 2 + 0.5, HANDLE - 1, HANDLE - 1);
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
      const r = $('.readout', root);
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
        e.at.textContent = bits.length && entries.length > 1 ? `| ${bits.join(', ')}` : '';
        if (cursor.entry === e) parts.push(...bits);
      });
      r.textContent = parts.join(' | ');
    }

    // ---- The pointer on the views. Waveform: click or drag to play from a time. Spectrogram: a click (under 4 px
    // of movement) plays from a time, also inside the box; any other drag draws a new box. Only the four corner
    // handles of the box change it: a drag on a handle moves that corner, and the opposite corner stays. Each view
    // has a margin of MARGIN px around it (the .hit element, see panel.css) that takes the pointer too, and a drag
    // keeps the pointer (pointer capture) until release: a point outside the view counts as the nearest point on
    // its edge.
    const MOVE = 4, HANDLE = 10, HANDLE_HIT = 8;  // HANDLE: the size of a handle; HANDLE_HIT: half its hit area
    let drag = null;
    // The point under the pointer in canvas pixels, clamped to the view, and its time and frequency.
    function at(e, ev) {
      const rect = e.over.getBoundingClientRect(), W = e.over.width, H = e.over.height;
      const x = Math.max(0, Math.min(W, (ev.clientX - rect.left) * W / rect.width));
      const y = Math.max(0, Math.min(H, (ev.clientY - rect.top) * H / rect.height));
      const [t0, t1] = range();
      const t = Math.max(0, t0 + x / e.over.width * (t1 - t0));
      const f = y >= e.top ? DSP.yToFreq((y - e.top) / SH) : null;
      return { x, y, t, f, entry: e };
    }
    // The box in canvas pixels of entry e.
    function boxRect(e) {
      const [t0, t1] = range(), W = e.over.width, X = t => (t - t0) / (t1 - t0) * W;
      const Y = f => e.top + DSP.freqToY(f) * SH;
      return { x0: X(box.t0), x1: X(box.t1), y0: Y(box.f1), y1: Y(box.f0) };
    }
    // The four corners of the box in pixels: [x, y, the x of the opposite corner, its y, the cursor].
    function corners(e) {
      const r = boxRect(e);
      return [[r.x0, r.y0, r.x1, r.y1, 'nwse-resize'], [r.x1, r.y1, r.x0, r.y0, 'nwse-resize'],
        [r.x1, r.y0, r.x0, r.y1, 'nesw-resize'], [r.x0, r.y1, r.x1, r.y0, 'nesw-resize']];
    }
    const hasBox = e => box && e.kind === 'file' && e.srcs[0] === box.src;
    const handleAt = (e, p) => (hasBox(e)
      ? corners(e).find(([x, y]) => Math.abs(p.x - x) <= HANDLE_HIT && Math.abs(p.y - y) <= HANDLE_HIT) : undefined);
    function boxFrom(e, x0, y0, x1, y1) {
      const [t0, t1] = range();
      const b = DSP.boxFromPixels(x0, y0 - e.top, x1, y1 - e.top, e.over.width, SH, t0, t1);
      b.t1 = Math.min(b.t1, e.files[0].dur);
      return { src: e.srcs[0], ...b };
    }
    function seek(e, t) {
      const src = e.kind === 'diff' ? e.srcs[1] : e.srcs[0];
      // The views share one time axis: a seek on another view keeps the seconds (and the box and the zoom).
      play(src, box && box.src === src ? Math.max(box.t0, Math.min(t, box.t1 - 0.001)) : t, t => t);
    }
    function grab(e, p) {
      if (e.kind !== 'file' || p.y < e.top || !e.files.length) return { kind: 'seek' };
      const h = handleAt(e, p);
      return h ? { kind: 'corner', fixed: [h[2], h[3]] } : { kind: 'new' };
    }
    // The sound that plays takes the new box at once: the loop edges and the filter cutoffs change in place.
    // If the filters need another shape (an edge reached the end of the axis), the sound starts again there.
    function retune() {
      if (!st.playing || !st.node || !box || box.src !== st.src) return;
      const f = done.get(st.src), paths = DSP.bandFilters(box.f0, box.f1, mode(), f.sr);
      const shape = list => JSON.stringify(list.map(path => path.map(n => n.type)));
      if (shape(paths) !== shape(st.filters) || box.t1 - box.t0 < 0.01) { play(st.src, pos()); return; }
      const now = pos();
      paths.forEach((path, i) => path.forEach((n, j) => { st.filters[i][j].frequency.value = n.frequency; }));
      st.node.loopStart = box.t0;
      st.node.loopEnd = box.t1;
      Object.assign(st, { offset: now, t0: ctx.currentTime, box: { ...box } });
    }
    function hook(e) {
      e.hit.addEventListener('pointermove', ev => {
        cursor = at(e, ev);
        if (drag && drag.e === e) {
          const p = cursor;
          if (Math.hypot(p.x - drag.p.x, p.y - drag.p.y) >= MOVE) drag.moved = true;
          if (drag.kind === 'seek') {
            if (performance.now() - drag.last > 80) { drag.last = performance.now(); seek(e, p.t); }
          } else if (drag.kind === 'corner') {
            setBox(boxFrom(e, drag.fixed[0], drag.fixed[1], p.x, p.y));
            retune();
          } else if (drag.moved) {
            setBox(boxFrom(e, drag.p.x, drag.p.y, p.x, p.y));
          }
        } else {
          const h = handleAt(e, cursor);
          e.hit.style.cursor = h ? h[4] : '';
        }
        overAll();
      });
      e.hit.addEventListener('pointerleave', () => { if (!drag) { cursor = null; overAll(); } });
      e.hit.addEventListener('pointerdown', ev => {
        if (ev.button !== 0) return;
        ev.preventDefault();
        e.hit.setPointerCapture(ev.pointerId);
        const p = at(e, ev);
        drag = { e, p, moved: false, last: performance.now(), ...grab(e, p) };
        if (drag.kind === 'seek') seek(e, p.t);
      });
      e.hit.addEventListener('pointerup', release);
      e.hit.addEventListener('pointercancel', release);
    }
    function release() {
      const d = drag;
      drag = null;
      if (!d || d.kind === 'seek') return;
      if (!d.moved) { seek(d.e, d.p.t); return; }  // a click: play from that time
      if (box && box.t1 - box.t0 < 0.01) { clearBox(); return; }
      if (d.kind === 'new') applyBox();
    }

    // ---- The zoom bar: all of the file in small, and a box on it for the range that the views show. Drag the
    // middle of the box to move it, and its left or right edge to move only that edge. A click outside the box
    // centers the view there. A double click, or Fit, shows all. It has the margin of the views, and capture.
    const bar = { canvas: $('canvas.overview', root), hit: $('.bar-hit', root), drag: null, env: null };
    const BAR_H = 28, BAR_EDGE = 8;
    function drawBar() {
      const c = bar.canvas;
      if (!c) return;
      const W = width(), end = tMax(), e = entries.find(x => x.kind === 'file' && x.files.length);
      if (c.width !== W) c.width = W;
      if (c.height !== BAR_H) c.height = BAR_H;
      const g = c.getContext('2d');
      g.clearRect(0, 0, W, BAR_H);
      if (!e) return;
      const f = e.files[0], key = `${f.src} ${W} ${end}`;
      if (!bar.env || bar.env.key !== key) {
        // The level of each column: the largest sample.
        const img = new Float32Array(W);
        for (let x = 0; x < W; x++) {
          const a = Math.floor(x / W * end * f.sr), b = Math.min(f.x.length, Math.floor((x + 1) / W * end * f.sr));
          let m = 0;
          for (let i = a; i < b; i++) { const v = Math.abs(f.x[i]); if (v > m) m = v; }
          img[x] = m;
        }
        bar.env = { key, img };
      }
      g.fillStyle = '#e8ecf4';
      g.fillRect(0, 0, W, BAR_H);
      g.fillStyle = '#579';
      bar.env.img.forEach((m, x) => { const h = Math.max(1, m * BAR_H); g.fillRect(x, (BAR_H - h) / 2, 1, h); });
      const [t0, t1] = range(), X = t => t / end * W, a = X(t0), b = X(t1);
      g.fillStyle = 'rgba(0,0,0,0.3)';
      g.fillRect(0, 0, a, BAR_H);
      g.fillRect(b, 0, W - b, BAR_H);
      g.strokeStyle = '#036';
      g.lineWidth = 2;
      g.strokeRect(a + 1, 1, Math.max(2, b - a - 2), BAR_H - 2);
      g.fillStyle = '#036';
      g.fillRect(a, 0, 4, BAR_H);
      g.fillRect(b - 4, 0, 4, BAR_H);
      if (st.src && e.srcs.includes(st.src)) { g.fillStyle = '#f00'; g.fillRect(Math.round(X(pos())), 0, 1, BAR_H); }
    }
    function barAt(ev) {
      const r = bar.canvas.getBoundingClientRect();
      return Math.max(0, Math.min(1, (ev.clientX - r.left) / r.width)) * bar.canvas.width;
    }
    if (bar.hit) {
      bar.hit.addEventListener('pointerdown', ev => {
        if (ev.button !== 0 || !entries.some(e => e.files.length)) return;
        ev.preventDefault();
        bar.hit.setPointerCapture(ev.pointerId);
        const x = barAt(ev), W = bar.canvas.width, end = tMax(), [t0, t1] = range();
        const a = t0 / end * W, b = t1 / end * W, da = Math.abs(x - a), db = Math.abs(x - b);
        let kind = da <= BAR_EDGE || db <= BAR_EDGE ? (da < db ? 'left' : 'right') : x > a && x < b ? 'pan' : 'center';
        if (kind === 'center') { const u = x / W * end; setView(u - (t1 - t0) / 2, u + (t1 - t0) / 2); kind = 'pan'; }
        bar.drag = { kind, x, view: range() };
      });
      bar.hit.addEventListener('pointermove', ev => {
        const d = bar.drag;
        if (!d) {
          const x = barAt(ev), W = bar.canvas.width, end = tMax(), [t0, t1] = range();
          const near = Math.min(Math.abs(x - t0 / end * W), Math.abs(x - t1 / end * W)) <= BAR_EDGE;
          bar.hit.style.cursor = near ? 'ew-resize' : 'grab';
          return;
        }
        const W = bar.canvas.width, end = tMax(), u = barAt(ev) / W * end, [a, b] = d.view;
        if (d.kind === 'left') setView(Math.min(u, b - MIN_VIEW), b);
        else if (d.kind === 'right') setView(a, Math.max(u, a + MIN_VIEW));
        else { const m = (barAt(ev) - d.x) / W * end; setView(a + m, b + m); }
      });
      const drop = () => { bar.drag = null; };
      bar.hit.addEventListener('pointerup', drop);
      bar.hit.addEventListener('pointercancel', drop);
      bar.hit.addEventListener('dblclick', () => setView(0, Infinity));
    }
    const fit = $('.fit', root);
    if (fit) fit.onclick = () => setView(0, Infinity);

    // ---- Controls. ----
    for (const k of ['f0', 'level', 'diff']) {
      const el = $(`.opt-${k}`, root);
      if (!el) continue;
      el.checked = opt[k];
      el.onchange = () => { opt[k] = el.checked; if (k === 'diff') build(); drawAll(); };
    }
    const remove = $('.opt-remove', root);
    if (remove) remove.onchange = () => { if (box) { setBox(box); if (st.playing) play(st.src, pos()); } };
    $('.play-pause', root).onclick = ev => { ev.currentTarget.blur(); toggle(); };
    $('.stop', root).onclick = ev => { ev.currentTarget.blur(); stop(); };
    // Keys: Space plays and pauses; Escape clears the box, or else stops.
    document.addEventListener('keydown', ev => {
      if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
      if (ev.key === ' ') { ev.preventDefault(); toggle(); }
      else if (ev.key === 'Escape' && !clearBox()) pause();
    });
    document.addEventListener('keyup', ev => { if (ev.key === ' ') ev.preventDefault(); });
    const resetBox = $('.reset-box', root);
    if (resetBox) resetBox.onclick = () => clearBox();
    setBox(null);
    window.addEventListener('resize', drawAll);
    build();

    // For tests and for the console: the box, the loop and the filters that play now.
    const debug = () => ({
      box: box && { ...box }, state: state(), view: range(), zoomed: !!view,
      loop: st.node ? { on: st.node.loop, start: st.node.loopStart, end: st.node.loopEnd } : null,
      filters: st.filters.map(path => path.map(n => ({ type: n.type, frequency: n.frequency.value }))),
    });
    const api = { show, play, open, pause, stop, toggle, state, clearBox, debug, entries: () => entries };
    window.__player = api;
    return api;
  }
  return { create };
})();
