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
  WAVE,
  sinePoints,
} from "./kit.ts";

const NOTES = "03-the-head/notes.md";
const MODEL = "../docs/model.md";
const CODE = "../src/aula_voice/model.py";
const ARCH = "../docs/arch/run-6-arm-23.md";

function stage(title: string, detail: string, x: number, y: number, color: m.Color = INK): m.Mobject {
  const box = greyBox(x, y, 2.8, 1.2, 0.4);
  return m.VGroup(box, label(title, color, 20).moveTo([x, y + 0.22]), label(detail, DIM, 16).moveTo([x, y - 0.28]));
}

export default defineChapter({
  heading: "One frame: trunk to wave",
  metaphor:
    "two doors into a ConvNeXt trunk, a spectrum of six hundred and one bins, then three hundred samples out of an inverse STFT.",
  rows: () => {
    let doors: m.Mobject;
    let trunkBox: m.Mobject;
    let outChips: m.Mobject;
    let spectrum: m.Mobject;

    return [
      paragraph`The trunk is the ConvNeXt stack inside the head. It takes two inputs for the same frame. The first concatenates the body input of one hundred ninety-two with the three condition numbers — one hundred ninety-five in — and a convolution lifts that to two hundred fifty-six channels. The second takes the one thousand eight hundred and three source features and lifts them to two hundred fifty-six, then adds them in.`({
        sources: [NOTES, CODE, MODEL, ARCH],
      }),
      say`The trunk is the ConvNeXt stack inside the head.`,
      show`On the left, two chips fade in: body input plus condition, 195 → 256, and source features, 1,803 → 256.``50%`((s) => {
        const a = stage("body input + curves", "195 → 256", -4.6, 1.3, INK);
        const b = stage("source features", "1,803 → 256", -4.6, -0.5, PITCH);
        doors = m.VGroup(a, b);
        s.play(m.FadeIn(a, b));
      }),
      say`It takes two inputs for the same frame. Both meet as two hundred fifty-six channels at the trunk input.`,
      show`Arrows from both chips meet a wide trunk box in the centre: 8 × ConvNeXt · 256.``50%`((s) => {
        trunkBox = m.VGroup(
          greyBox(1.2, 0.4, 3.8, 2.6, 0.4),
          label("ConvNeXt trunk", INK, 24).moveTo([1.2, 0.85]),
          label("8 blocks · 256 channels", DIM, 18).moveTo([1.2, 0.2]),
          label("inner 768 · kernel 7", DIM, 16).moveTo([1.2, -0.25]),
        );
        const a1 = arrow([-3.15, 1.3], [-0.75, 0.9], DIM, 2);
        const a2 = arrow([-3.15, -0.5], [-0.75, -0.1], PITCH, 2);
        s.play(m.FadeIn(trunkBox), m.GrowArrow(a1), m.GrowArrow(a2));
        trunkBox = m.VGroup(trunkBox, a1, a2);
      }),

      paragraph`Eight ConvNeXt blocks run at two hundred fifty-six channels. The output layer writes three numbers for each of the six hundred and one bins: a log magnitude — how loud that twenty-hertz band is — a phase correction — how to nudge the source's phase so the harmonic stays locked — and an aperiodic log magnitude for breath and noise between the lines.`({
        sources: [NOTES, CODE, MODEL],
      }),
      say`Eight ConvNeXt blocks run at two hundred fifty-six channels.`,
      say`For each bin the trunk writes three numbers.`,
      show`Under the trunk, three small chips appear in a row: magnitude, phase Δ, aperiodic — each × 601.``50%`((s) => {
        outChips = m.VGroup(
          stage("magnitude", "how loud · × 601", -1.5, -2.0, ENERGY),
          stage("phase Δ", "nudge · × 601", 1.2, -2.0, PHASE),
          stage("aperiodic", "breath · × 601", 3.9, -2.0, PHASE),
        );
        s.play(m.FadeIn(outChips));
      }),
      say`Magnitude is how loud that twenty-hertz band is. Phase correction nudges the source's phase so the harmonic stays locked. Without phase, the bins would not line up as a wave.`,

      paragraph`The harmonic spectrum is the predicted magnitude, times the phase correction, times the source's own phase — so each harmonic still follows F0. The aperiodic spectrum is the non-harmonic part, with a fixed phase table, not random noise. The two spectra add. The inverse STFT — same Hann window, hop three hundred, overlap-add — turns that into three hundred new samples for the frame.`({
        sources: [NOTES, CODE, MODEL, ARCH],
      }),
      say`The harmonic spectrum multiplies magnitude and phase correction by the source's phase, so each harmonic still follows F0.`,
      show`The input chips and the three output chips leave. A schematic spectrum grows under the trunk: blue magnitude, violet ticks, amber source phase arrow.``75%`((s) => {
        s.play(m.FadeOut(doors, outChips));
        const base = m.Line([-2.0, -1.6], [3.2, -1.6]).setStroke(FAINT, { width: 2, opacity: 1 });
        const magPoints: m.Point[] = [];
        for (let i = 0; i <= 20; i++) {
          const t = i / 20;
          magPoints.push([-2.0 + t * 5.2, -1.6 + 0.2 + 1.0 * Math.exp(-2.5 * t) * (0.55 + 0.45 * Math.sin(7 * t))]);
        }
        const mag = m.Polyline(...magPoints).setStroke(ENERGY, { width: 3, opacity: 1 });
        const ticks = m.VGroup(
          ...Array.from({ length: 10 }, (_, i) => {
            const x = -1.8 + i * 0.45;
            return m.Line([x, -1.55], [x, -1.35]).setStroke(PHASE, { width: 2, opacity: 1 });
          }),
        );
        const cx: m.Point = [4.6, -0.9];
        const phasor = arrow(cx, [cx[0]! + 0.5, cx[1]! + 0.3], PITCH, 3);
        const ring = m.Circle({ radius: 0.35 }).setStroke(PITCH, { width: 2, opacity: 0.7 }).moveTo(cx);
        const name = label("× source phase", PITCH, 16).moveTo([4.6, -0.35]);
        spectrum = m.VGroup(base, mag, ticks, phasor, ring, name);
        s.play(m.Create(base), m.Create(mag), m.FadeIn(ticks, ring, name), m.GrowArrow(phasor));
      }),
      say`The aperiodic part is breath and noise between the lines, with a fixed phase table and no random seed.`,
      show`A violet hatch fades under the magnitude envelope, labelled aperiodic · fixed table.``40%`((s) => {
        const hatch = m.VGroup(
          ...Array.from({ length: 8 }, (_, i) =>
            m
              .DashedLine([-1.8 + i * 0.55, -1.55], [-1.55 + i * 0.55, -1.05], { numDashes: 3 })
              .setStroke(PHASE, { width: 1.5, opacity: 0.55 }),
          ),
        );
        const name = label("aperiodic · fixed table", PHASE, 16).moveTo([1.5, -2.15]);
        s.play(m.FadeIn(hatch, name));
        spectrum = m.VGroup(spectrum, hatch, name);
      }),
      say`The inverse STFT — Hann window, hop three hundred, overlap-add — turns that spectrum into three hundred new samples.`,
      show`The spectrum and trunk compress into a green wave on the right: 300 samples. A note under it: hop 300 · overlap-add.``100%`((s) => {
        const w = m.Polyline(...sinePoints(-1.5, 6.0, -2.3, 0.5, 5)).setStroke(WAVE, { width: 3.5, opacity: 1 });
        const wName = label("300 samples", WAVE, 22).moveTo([2.2, -3.0]);
        const tip = label("Hann · hop 300 · overlap-add", DIM, 16).moveTo([2.2, -3.45]);
        s.play(
          m.FadeOut(spectrum, trunkBox, { targetPosition: [4, -2.3], scale: 0.2 }),
          m.Create(w, { runTime: 1.8 }),
          m.FadeIn(wName, tip),
        );
      }),
    ];
  },
});
