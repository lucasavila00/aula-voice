// The listening page (aula_voice.listen): a click on a cell plays it in the player panel (panel.js) and shows
// its views there. One sound at a time; a sound loops. A click on another cell of the playing probe goes on at
// the same fraction of the speech. The page gets a file only when it is played.
(() => {
  document.body.classList.add('js');
  document.querySelector('.help').hidden = false;
  const cells = [...document.querySelectorAll('td.cell')];
  const src = td => td.querySelector('a').getAttribute('href');
  const bySrc = new Map(cells.map(td => [src(td), td]));
  const panel = Panel.create(document.getElementById('panel'), {
    loop: true,
    onLoad: (s, state) => { const td = bySrc.get(s); if (td) td.classList.toggle('loading', state === 'loading'); },
    onChange: mark,
  });

  function mark(state) {
    const td = state.src && bySrc.get(state.src), playing = td && state.playing ? td.closest('section') : null;
    document.querySelectorAll('section[data-title]').forEach(s => {
      const on = s === playing, b = s.querySelector('.play');
      s.classList.toggle('playing', on);
      b.textContent = on ? '■' : '▶';
      b.setAttribute('aria-label', on ? 'Stop' : 'Play');
      b.title = on ? 'Stop' : 'Play (loops the probe)';
    });
  }
  const selected = s => s.querySelector('td.selected') || s.querySelector('td.cell');
  function select(td) {
    td.closest('section').querySelectorAll('td.selected').forEach(c => c.classList.remove('selected'));
    td.classList.add('selected');
  }
  function play(td) {
    const s = td.closest('section'), state = panel.state(), old = state.src && bySrc.get(state.src);
    const same = state.playing && old && old.closest('section') === s && state.dur;
    if (state.playing && !same) panel.pause();
    select(td);
    panel.show([{ src: src(td), name: td.title }], `${td.title} · ${s.dataset.title}`);
    const fraction = same ? state.pos / state.dur : 0;
    panel.play(src(td), f => fraction * f.dur);
  }
  const playingHere = td => { const st = panel.state(); return st.playing && st.src === src(td); };

  document.querySelectorAll('section[data-title]').forEach(s => {
    const button = s.querySelector('.play');
    button.hidden = false;
    button.addEventListener('click', () => {
      if (s.classList.contains('playing')) panel.pause();
      else if (selected(s)) play(selected(s));
    });
    const run1 = s.querySelectorAll('tr[data-run=run1] td.cell');
    const first = run1.length ? run1[run1.length - 1] : s.querySelector('td.cell');  // the newest step of run 1
    if (first) first.classList.add('selected');
  });
  cells.forEach(td => td.addEventListener('click', event => {
    event.preventDefault();
    if (td.classList.contains('selected') && playingHere(td)) panel.pause();
    else play(td);
  }));
  document.addEventListener('keydown', ev => {
    if (ev.key === 'Escape') panel.pause();
  });
})();
