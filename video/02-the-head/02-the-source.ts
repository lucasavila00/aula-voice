import { defineChapter, m, say, show } from "@beff/aula";

import {
  DIM,
  FAINT,
  INK,
  label,
  paragraph,
  PITCH,
  sinePoints,
} from "./kit.ts";

const NOTES = "02-the-head/notes.md";
const ARCH = "../docs/arch/run-6-arm-23.md";
const ADR = "../docs/adr/001-run-6-narrator-head.md";
const MODEL = "../docs/model.md";

export default defineChapter({
  heading: "The source",
  metaphor:
    "a stack of amber harmonic sines at the predicted pitch, cut off at five kilohertz, so phase follows F0 instead of being invented per frequency.",
  rows: () => {
    let f0Line: m.Mobject;
    let harmonics: m.Mobject;
    let limit: m.Mobject;

    return [
      paragraph`The new head starts from a harmonic source at the predicted pitch, so phase follows F0 instead of being invented per frequency.`({
        sources: [NOTES, ARCH, ADR, MODEL],
      }),
      say`The new head does not invent the phase of each harmonic from scratch.`,
      show`An amber horizontal baseline fades in across the middle of the frame: the time axis of one voiced stretch. A short amber pulse mark sits at its left end.``25%`((s) => {
        f0Line = m.Line([-5.5, 0], [5.5, 0]).setStroke(PITCH, { width: 3, opacity: 1 });
        const pulse = m.Dot([-5.5, 0], { radius: 0.1, color: PITCH });
        s.play(m.Create(f0Line), m.FadeIn(pulse));
        f0Line = m.VGroup(f0Line, pulse);
      }),
      say`It builds a sum of harmonics at the predicted pitch.`,
      show`Five amber sine waves stack above and below the baseline, each faster than the one below: the fundamental and its multiples. They are schematic. The name pitch appears under the slowest.``100%`((s) => {
        const cycles = [1, 2, 3, 4, 5];
        const amps = [0.55, 0.4, 0.3, 0.22, 0.16];
        const waves = cycles.map((c, i) =>
          m.Polyline(...sinePoints(-5.5, 5.5, 0, amps[i]!, c)).setStroke(PITCH, {
            width: 2.5,
            opacity: 0.95 - i * 0.12,
          }),
        );
        harmonics = m.VGroup(...waves);
        const f0Name = label("pitch", PITCH, 22).moveTo([-4.8, -0.85]);
        s.play(m.LaggedStart(...waves.map((w) => m.Create(w)), { lagRatio: 0.25, runTime: 2.5 }), m.FadeIn(f0Name));
        harmonics = m.VGroup(harmonics, f0Name);
      }),
      say`Those harmonics stop at about five kilohertz.`,
      show`A vertical amber cut line drops at the right third of the stack. The two highest, faintest sines beyond it fade out. A label 5 kHz marks the cut.``40%`((s) => {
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
      say`Because the source is locked to the pitch curve, each harmonic's phase follows F0.`,
      show`A short dim note fades in under the stack: phase follows pitch. The baseline, harmonics and cut stay.``25%`((s) => {
        const tip = label("phase follows pitch", DIM, 22).moveTo([0, -2.0]);
        s.play(m.FadeIn(tip));
        limit = m.VGroup(limit, tip);
      }),
    ];
  },
});
