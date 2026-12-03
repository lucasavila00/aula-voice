// The folder page (aula_voice.play): the grid of files on the left, the player panel (panel.js) on the right.
// The panel shows the selected files (A, B, ... and the difference B - A), or else the file that played last.
(() => {
  const $$ = (s, el = document) => [...el.querySelectorAll(s)];
  const buttons = $$('button[data-src]');
  const bySrc = new Map(buttons.map(b => [b.dataset.src, b]));
  const item = src => ({ src, name: bySrc.get(src).dataset.name, rate: bySrc.get(src).dataset.rate });
  let selected = [];                  // the selected files, in the order of selection: A, B, ...
  let focus = null;                   // the file shown when nothing is selected: the last played

  const panel = Panel.create(document.getElementById('panel'), {
    onLoad: (src, state, err) => {
      const b = bySrc.get(src);
      if (!b) return;
      b.classList.toggle('loading', state === 'loading');
      b.classList.toggle('bad', state === 'bad');
      if (err) b.title = String(err);
    },
    onChange: st => {
      buttons.forEach(b => b.classList.toggle('on', st.playing && b.dataset.src === st.src));
      $$('tr.current').forEach(r => r.classList.remove('current'));
      if (st.src) bySrc.get(st.src).closest('tr').classList.add('current');
    },
  });
  const show = () => panel.show((selected.length ? selected : focus ? [focus] : []).map(item));
  // With nothing selected, the panel shows the file that plays.
  // Plays, or only shows the file if the user paused or stopped (panel.open).
  function play(src, from, keep) {
    if (panel.state().src === src) panel.play(src, from);
    else panel.open(src, from, keep);
    if (!selected.length && focus !== src) { focus = src; show(); }
  }

  function select(srcs, on) {
    selected = on ? [...selected, ...srcs.filter(s => !selected.includes(s))] : selected.filter(s => !srcs.includes(s));
    $$('input.sel').forEach(c => { c.checked = selected.includes(c.closest('td').querySelector('button').dataset.src); });
    $$('td.selected').forEach(td => td.classList.remove('selected'));
    selected.forEach(s => bySrc.get(s).closest('td').classList.add('selected'));
    show();
  }
  const toggleGroup = srcs => select(srcs, !srcs.every(s => selected.includes(s)));
  document.getElementById('clear').onclick = () => select(selected, false);

  // ---- The grid. ----
  buttons.forEach(b => b.onclick = () => {
    b.blur();
    const st = panel.state();
    if (st.src === b.dataset.src && st.playing) panel.pause(); else play(b.dataset.src, 0);
  });
  $$('input.sel').forEach(c => c.onchange = () => select([c.closest('td').querySelector('button').dataset.src], c.checked));
  $$('th.item').forEach(th => th.onclick = () => toggleGroup($$('button[data-src]', th.closest('tr')).map(b => b.dataset.src)));
  $$('th.variant').forEach(th => th.onclick = () => {
    const n = +th.dataset.col;
    toggleGroup($$('tr').map(r => r.children[n] && r.children[n].querySelector('button[data-src]')).filter(Boolean)
      .map(b => b.dataset.src));
  });

  // ---- Keys (Space and Escape are the panel's). ----
  document.addEventListener('keydown', ev => {
    if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
    const k = ev.key.toLowerCase(), st = panel.state();
    // A and B keep the play position, and the box, in seconds.
    if ((k === 'a' || k === 'b') && selected.length >= 2) { play(selected[k === 'a' ? 0 : 1], st.pos, t => t); return; }
    const n = +ev.key;
    if (!(n >= 1 && n <= 9)) return;
    const row = st.src ? bySrc.get(st.src).closest('tr') : document.querySelector('tr:has(button[data-src])');
    const b = row && row.children[n] && row.children[n].querySelector('button[data-src]');
    if (b) play(b.dataset.src, 0);
  });
})();
