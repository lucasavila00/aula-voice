// The listening page (aula_voice.listen): a click on a cell plays it in the player panel (panel.js) and shows
// its views there. The transport (play, pause, stop) and the keys are the panel's. One sound at a time; a
// sound loops. A click on another cell of the playing probe goes on at the same fraction of the speech, and
// keeps the box on the spectrogram by the same rule. The page gets a file only when it is played.
(() => {
  document.body.classList.add('js');
  document.querySelector('.help').hidden = false;
  const cells = [...document.querySelectorAll('td.cell')];
  const src = td => td.querySelector('a').getAttribute('href');
  const bySrc = new Map(cells.map(td => [src(td), td]));
  const panel = Panel.create(document.getElementById('panel'), {
    loop: true,
    onLoad: (s, state) => { const td = bySrc.get(s); if (td) td.classList.toggle('loading', state === 'loading'); },
    onChange: state => {
      const td = state.src && bySrc.get(state.src), playing = td && state.playing ? td.closest('section') : null;
      document.querySelectorAll('section.playing').forEach(s => s.classList.remove('playing'));
      if (playing) playing.classList.add('playing');
    },
  });

  // A sound is selected (playing, paused or stopped) on the same probe: keep its position and its box.
  // If it was paused or stopped, the new cell waits for Play (panel.open).
  function play(td) {
    const s = td.closest('section'), state = panel.state(), old = state.src && bySrc.get(state.src);
    const same = old && old.closest('section') === s && state.dur;
    cells.forEach(c => c.classList.remove('selected'));
    td.classList.add('selected');
    // The play position (and the box) is kept by its fraction of the speech, on the same probe only.
    const fraction = same ? state.pos / state.dur : 0;
    const keep = same ? (t, old, now) => t / old.dur * now.dur : null;
    if (state.src === src(td)) panel.play(src(td), state.pos);  // a click on the paused cell plays it
    else panel.open(src(td), f => fraction * f.dur, keep);
    panel.show([{ src: src(td), name: td.title }], `${td.title} · ${s.dataset.title}`);
  }
  cells.forEach(td => td.addEventListener('click', event => {
    event.preventDefault();
    const st = panel.state();
    if (st.playing && st.src === src(td)) panel.pause();
    else play(td);
  }));
})();
