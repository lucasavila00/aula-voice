import { defineChapter, m, say, show } from "@beff/aula";

import {
  arrow,
  DIM,
  FAINT,
  greyBox,
  INK,
  label,
  paragraph,
  PITCH,
  PHASE,
  ENERGY,
  sinePoints,
} from "./kit.ts";

const NOTES = "02-the-head/notes.md";
const MODEL = "../docs/model.md";
const CODE = "../src/aula_voice/model.py";
const ARCH = "../docs/arch/run-6-arm-23.md";

export default defineChapter({
  heading: "One frame: the source",
  metaphor:
    "one pitch number becomes a short stack of harmonics, then six hundred and one spectrum bins the trunk can read.",
  rows: () => {
    let pitchChip: m.Mobject;
    let source: m.Mobject;
    let stft: m.Mobject;

    return [
      paragraph`Take one frame. Its pitch is a single number: log F0 against two hundred hertz, clamped so F0 stays between fifty and six hundred hertz. The head builds a harmonic source from that F0 alone — voicing and energy do not enter the source.`({
        sources: [NOTES, CODE, MODEL],
      }),
      say`Take one frame. Its pitch is a single number: log F0 against two hundred hertz.`,
      show`An amber chip labelled pitch fades in on the left: one number per frame, F0 in 50 to 600 Hz.``40%`((s) => {
        const box = greyBox(-4.8, 1.2, 3.2, 1.5, 0.4);
        const t = label("pitch → F0", PITCH, 24).moveTo([-4.8, 1.45]);
        const d = label("50–600 Hz", DIM, 18).moveTo([-4.8, 0.9]);
        pitchChip = m.VGroup(box, t, d);
        s.play(m.FadeIn(pitchChip));
      }),
      say`The head builds a harmonic source from that F0 alone.`,
      show`An amber arrow grows from the pitch chip to the centre.``25%`((s) => {
        const a = arrow([-3.15, 1.2], [-1.4, 0.4], PITCH, 3);
        s.play(m.GrowArrow(a));
        pitchChip = m.VGroup(pitchChip, a);
      }),

      paragraph`The source is a sum of sines at F0, 2 F0, 3 F0, and so on, up to about five kilohertz. At two hundred hertz that is about twenty-five harmonics; at fifty hertz, about one hundred. Each harmonic starts at a fixed hashed phase, so the same pitch curve always makes the same source wave.`({
        sources: [NOTES, CODE, MODEL, ARCH],
      }),
      say`The source is a sum of sines at F0, two F0, three F0, up to about five kilohertz.`,
      show`Five amber sine waves stack at the centre: the fundamental and its multiples. A cut line at the right marks 5 kHz.``100%`((s) => {
        const cycles = [1, 2, 3, 4, 5];
        const amps = [0.55, 0.4, 0.3, 0.22, 0.16];
        const waves = cycles.map((c, i) =>
          m.Polyline(...sinePoints(-1.2, 3.2, 0.2, amps[i]!, c)).setStroke(PITCH, {
            width: 2.5,
            opacity: 0.95 - i * 0.12,
          }),
        );
        const cut = m.Line([2.4, -1.0], [2.4, 1.4]).setStroke(PITCH, { width: 3, opacity: 1 });
        const cutLabel = label("≈5 kHz", PITCH, 18).moveTo([2.4, 1.7]);
        const count = label("~25 harmonics at 200 Hz", DIM, 18).moveTo([1.0, -1.3]);
        source = m.VGroup(...waves, cut, cutLabel, count);
        s.play(m.LaggedStart(...waves.map((w) => m.Create(w)), { lagRatio: 0.2, runTime: 2.2 }), m.FadeIn(cut, cutLabel, count));
      }),
      say`At two hundred hertz that is about twenty-five harmonics. Each starts at a fixed hashed phase.`,
      show`A dim note under the stack: seeded start phases · same F0 → same source.``30%`((s) => {
        const tip = label("seeded phases · same F0 → same source", DIM, 18).moveTo([1.0, -1.85]);
        s.play(m.FadeIn(tip));
        source = m.VGroup(source, tip);
      }),

      paragraph`A short-time Fourier transform reads that source with a window of one thousand two hundred samples — fifty milliseconds — centred on the frame. The result is six hundred and one complex bins. Bins above about five kilohertz have no source. For each bin the head keeps three numbers: the log magnitude, and the cosine and sine of the phase: one thousand eight hundred and three features in all.`({
        sources: [NOTES, CODE, MODEL, ARCH],
      }),
      say`A short-time Fourier transform — the STFT from chapter one — reads that source with a window of one thousand two hundred samples.`,
      show`The sine stack compresses into a spectrum on the right: amber magnitude bars and a violet phase mark. The name STFT · 601 bins appears above it.``75%`((s) => {
        s.play(source.animate.setOpacity(0.35), pitchChip.animate.setOpacity(0.55));
        const bars = m.VGroup(
          ...[0.95, 0.75, 0.55, 0.4, 0.28, 0.18].map((h, i) =>
            m
              .Rectangle({ width: 0.32, height: h })
              .setStroke(PITCH, { width: 0 })
              .setFill(PITCH, { opacity: 0.8 })
              .moveTo([4.0 + i * 0.4, -0.6 + h / 2]),
          ),
        );
        const phase = m
          .Arc({ radius: 0.55, startAngle: -0.5, angle: 1.4, arcCenter: [6.3, -0.2] })
          .setStroke(PHASE, { width: 3, opacity: 0.9 });
        const name = label("STFT · 601 bins", INK, 20).moveTo([5.0, 1.0]);
        const win = label("window 1,200 samples", DIM, 16).moveTo([5.0, 0.55]);
        stft = m.VGroup(bars, phase, name, win);
        s.play(m.FadeIn(bars, { lagRatio: 0.08 }), m.Create(phase), m.FadeIn(name, win));
      }),
      say`For each bin: log magnitude, cosine of phase, sine of phase — one thousand eight hundred and three features.`,
      show`Under the spectrum, a chip: 3 × 601 = 1,803 → trunk.``40%`((s) => {
        const box = greyBox(5.0, -1.7, 3.6, 0.9, 0.4);
        const t = label("3 × 601 = 1,803 → trunk", ENERGY, 18).moveTo([5.0, -1.7]);
        const feat = m.VGroup(box, t);
        s.play(m.FadeIn(feat));
        stft = m.VGroup(stft, feat);
      }),
      say`Those features feed the trunk — the ConvNeXt stack inside the head that edits the spectrum. Above the five kilohertz cut there is still no source — the trunk will fill that band itself.`,
      show`A dim note at the bottom: no source above ≈5 kHz.``25%`((s) => {
        const note = label("no source above ≈5 kHz", FAINT, 18).moveTo([0, -2.6]);
        s.play(m.FadeIn(note));
      }),
    ];
  },
});
