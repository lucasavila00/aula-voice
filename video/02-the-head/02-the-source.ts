import { defineChapter, m, say, show } from "@beff/aula";

import {
  arrow,
  DIM,
  ENERGY,
  FAINT,
  greyBox,
  INK,
  label,
  paragraph,
  PHASE,
  PITCH,
  sinePoints,
} from "./kit.ts";

const NOTES = "02-the-head/notes.md";
const ARCH = "../docs/arch/run-6-arm-23.md";
const ADR = "../docs/adr/001-run-6-narrator-head.md";
const MODEL = "../docs/model.md";
const CODE = "../src/aula_voice/model.py";

export default defineChapter({
  heading: "The source",
  metaphor:
    "a stack of amber harmonic sines at F0, each with a fixed hashed start phase, cut off at five kilohertz, then folded by an STFT into three feature strips that feed the head.",
  rows: () => {
    let f0Line: m.Mobject;
    let harmonics: m.Mobject;
    let phases: m.Mobject;
    let limit: m.Mobject;
    let stftBox: m.Mobject;
    let features: m.Mobject;
    let mute: m.Mobject;

    return [
      paragraph`The chosen head starts from a seeded harmonic source at the predicted F0, clamped from fifty to six hundred hertz, with each harmonic's start phase fixed by hash32, harmonics only up to five kilohertz, and the running phase of F0 summed in float64.`({
        sources: [NOTES, ARCH, ADR, MODEL, CODE],
      }),
      say`The chosen head does not invent the phase of each harmonic from scratch.`,
      show`An amber horizontal baseline fades in across the middle of the frame: the time axis of one voiced stretch. A short amber pulse mark sits at its left end.``25%`((s) => {
        f0Line = m.Line([-5.5, 0], [5.5, 0]).setStroke(PITCH, { width: 3, opacity: 1 });
        const pulse = m.Dot([-5.5, 0], { radius: 0.1, color: PITCH });
        s.play(m.Create(f0Line), m.FadeIn(pulse));
        f0Line = m.VGroup(f0Line, pulse);
      }),
      say`It builds a sum of harmonics at the predicted F0, clamped from fifty to six hundred hertz.`,
      show`Five amber sine waves stack above and below the baseline, each faster than the one below: the fundamental and its multiples. They are schematic. The name F0 appears under the slowest.``100%`((s) => {
        const cycles = [1, 2, 3, 4, 5];
        const amps = [0.55, 0.4, 0.3, 0.22, 0.16];
        const waves = cycles.map((c, i) =>
          m.Polyline(...sinePoints(-5.5, 5.5, 0, amps[i]!, c)).setStroke(PITCH, {
            width: 2.5,
            opacity: 0.95 - i * 0.12,
          }),
        );
        harmonics = m.VGroup(...waves);
        const f0Name = label("F0", PITCH, 22).moveTo([-4.8, -0.85]);
        s.play(m.LaggedStart(...waves.map((w) => m.Create(w)), { lagRatio: 0.25, runTime: 2.5 }), m.FadeIn(f0Name));
        harmonics = m.VGroup(harmonics, f0Name);
      }),
      say`Harmonic k starts at a fixed phase from hash32 of a seed plus k. The table is fixed, so every run matches.`,
      show`Five small violet ticks appear at the left end of each sine, each at a different height on its cycle: the hashed start phases. A tiny label hash32 sits beside them.``15%`((s) => {
        const ticks = [0.2, 0.9, 1.7, 2.4, 3.5].map((ph, i) => {
          const y = 0.55 * Math.sin(ph) * (1 - i * 0.12);
          return m
            .Line([-5.5, y - 0.12], [-5.5, y + 0.12])
            .setStroke(PHASE, { width: 4, opacity: 1 })
            .shift([0.15 * i, 0]);
        });
        const hashLabel = label("hash32 start phases", PHASE, 18).moveTo([-3.2, 1.55]);
        phases = m.VGroup(...ticks, hashLabel);
        s.play(m.FadeIn(phases, { lagRatio: 0.1 }));
      }),
      say`Harmonics go up to five kilohertz only. That is harmonic limit zero point two zero eight three times twenty-four kilohertz.`,
      show`A vertical amber cut line drops at the right third of the stack. The two highest, faintest sines beyond it fade out. A label five kHz marks the cut.``15%`((s) => {
        const xCut = 2.0;
        const cut = m.Line([xCut, -1.4], [xCut, 1.4]).setStroke(PITCH, { width: 3, opacity: 1 });
        const cutLabel = label("5 kHz", PITCH, 20).moveTo([xCut, 1.7]);
        const muted = m
          .Rectangle({ width: 3.2, height: 2.6 })
          .setStroke(FAINT, { width: 0 })
          .setFill(FAINT, { opacity: 0.35 })
          .moveTo([(xCut + 5.5) / 2, 0]);
        limit = m.VGroup(cut, cutLabel, muted);
        s.play(m.Create(cut), m.FadeIn(cutLabel), m.FadeIn(muted));
      }),
      say`The running phase of F0 is summed in float64, so the harmonics stay locked to the pitch curve.`,

      paragraph`A source STFT with window twelve hundred, hop three hundred and six hundred and one bins, frame for frame with the output, turns each bin into scaled log magnitude plus cosine and sine of phase; bins above five thousand and forty hertz get no source.`({
        sources: [NOTES, ARCH, MODEL, CODE],
      }),
      say`A short-time Fourier transform, or STFT, takes this source, frame by frame with the output.`,
      show`The harmonic stack, phases and cut compress into a grey STFT box on the left, labelled source STFT. Window twelve hundred and hop three hundred sit as small labels under it.``75%`((s) => {
        const box = greyBox(-3.6, 0.1, 3.2, 2.4, 0.45);
        const name = label("source STFT", INK, 24).moveTo([-3.6, 0.55]);
        const win = label("window 1200 · hop 300", DIM, 18).moveTo([-3.6, -0.35]);
        const bins = label("601 bins", DIM, 18).moveTo([-3.6, -0.75]);
        stftBox = m.VGroup(box, name, win, bins);
        s.play(
          m.FadeOut(f0Line, harmonics, phases, limit, { targetPosition: [-3.6, 0.1], scale: 0.2 }),
          m.FadeIn(stftBox),
          { runTime: 1.8 },
        );
      }),
      say`For each of six hundred and one bins it makes three features: scaled log magnitude, and the cosine and sine of the phase.`,
      show`Three horizontal strips grow out of the STFT box to the right: a blue strip for log magnitude, and two violet strips for cos and sin of phase. They are schematic feature rails into the trunk.``100%`((s) => {
        const y0 = [0.85, 0.1, -0.65];
        const colors = [ENERGY, PHASE, PHASE];
        const names = ["log mag", "cos phase", "sin phase"];
        const strips = y0.map((y, i) => {
          const rail = m
            .Rectangle({ width: 4.6, height: 0.45 })
            .setStroke(colors[i]!, { width: 2, opacity: 1 })
            .setFill(colors[i]!, { opacity: 0.35 })
            .moveTo([1.8, y]);
          const name = label(names[i]!, INK, 18).moveTo([1.8, y]);
          const into = arrow([-2.0, y], [-0.55, y], colors[i]!, 2);
          return m.VGroup(into, rail, name);
        });
        features = m.VGroup(...strips);
        s.play(m.LaggedStart(...strips.map((g) => m.FadeIn(g, { shift: [0.4, 0] })), { lagRatio: 0.25, runTime: 3.5 }));
      }),
      say`Bins above five thousand and forty hertz get no source. Above that cut the head will make its own sound later.`,
      show`The rightmost fifth of each feature strip turns faint and empty: a mute zone with a dashed outline and the label no source.``15%`((s) => {
        const muteZone = m
          .Rectangle({ width: 1.1, height: 2.4 })
          .setStroke(DIM, { width: 2, opacity: 1 })
          .setFill(FAINT, { opacity: 0.25 })
          .moveTo([3.55, 0.1]);
        // dashed look via DashedVMobject on a copy outline
        const outline = m
          .DashedVMobject(
            m.Rectangle({ width: 1.1, height: 2.4 }).setStroke(DIM, { width: 2, opacity: 1 }).moveTo([3.55, 0.1]),
            { numDashes: 24, dashedRatio: 0.55 },
          );
        const muteLabel = label("no source", DIM, 18).moveTo([3.55, -1.35]);
        const hz = label("above 5040 Hz", DIM, 16).moveTo([3.55, 1.55]);
        mute = m.VGroup(muteZone, outline, muteLabel, hz);
        s.play(m.FadeIn(mute));
      }),
    ];
  },
});
