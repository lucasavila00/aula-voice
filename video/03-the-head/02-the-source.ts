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

const NOTES = "03-the-head/notes.md";
const MODEL = "../docs/model.md";
const CODE = "../src/aula_voice/model.py";
const ARCH = "../docs/arch/run-6-arm-23.md";

export default defineChapter({
  heading: "One frame: the source",
  metaphor:
    "one pitch number becomes a short stack of harmonics, then six hundred and one spectrum bins the trunk can read.",
  camera: "off",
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

      paragraph`The source is a sum of sines at F0, 2 F0, 3 F0, and so on, up to about five kilohertz.`({
        sources: [NOTES, CODE, MODEL, ARCH],
      }),
      say`The source is a sum of sines at F0, two F0, three F0, up to about five kilohertz.`,
      show`Five amber sine waves stack at the centre: the fundamental and its multiples.``100%`((s) => {
        const cycles = [1, 2, 3, 4, 5];
        const amps = [0.55, 0.4, 0.3, 0.22, 0.16];
        const waves = cycles.map((c, i) =>
          m.Polyline(...sinePoints(-1.2, 3.2, 0.2, amps[i]!, c)).setStroke(PITCH, {
            width: 2.5,
            opacity: 0.95 - i * 0.12,
          }),
        );
        source = m.VGroup(...waves);
        s.play(m.LaggedStart(...waves.map((w) => m.Create(w)), { lagRatio: 0.2, runTime: 2.2 }));
      }),

      paragraph`The five kilohertz cut is the highest harmonic the source is allowed to carry; above it there is no source — a later stack of layers, the trunk, will invent that part of the sound.`({
        sources: [NOTES, CODE, MODEL, ARCH],
      }),
      say`The five kilohertz cut is the highest harmonic the source may carry. Above it there is no source — a later stack of layers, the trunk, will invent that part of the sound.`,
      show`A cut line at the right of the stack marks 5 kHz.``30%`((s) => {
        const cut = m.Line([2.4, -1.0], [2.4, 1.4]).setStroke(PITCH, { width: 3, opacity: 1 });
        const cutLabel = label("≈5 kHz cut", PITCH, 18).moveTo([2.4, 1.7]);
        s.play(m.Create(cut), m.FadeIn(cutLabel));
        source = m.VGroup(source, cut, cutLabel);
      }),

      paragraph`The count of harmonics is about five thousand divided by F0: about twenty-five at two hundred hertz. Each harmonic starts at a fixed phase, so the same pitch curve always makes the same source wave.`({
        sources: [NOTES, CODE, MODEL, ARCH],
      }),
      say`The harmonic count is about five thousand divided by F0 — about twenty-five at two hundred hertz.`,
      show`Under the stack, a dim note: ~25 harmonics at 200 Hz.``30%`((s) => {
        const count = label("~25 harmonics at 200 Hz", DIM, 18).moveTo([1.0, -1.3]);
        s.play(m.FadeIn(count));
        source = m.VGroup(source, count);
      }),
      say`Each harmonic starts at a fixed phase, so the same pitch curve always makes the same source.`,
      show`A dim note under the stack: fixed phases · same F0 → same source.``30%`((s) => {
        const tip = label("fixed phases · same F0 → same source", DIM, 18).moveTo([1.0, -1.85]);
        s.play(m.FadeIn(tip));
        source = m.VGroup(source, tip);
      }),

      paragraph`The STFT of that source uses the same window as the inverse: one thousand two hundred samples, so again six hundred and one bins at twenty hertz.`({
        sources: [NOTES, CODE, MODEL, ARCH],
      }),
      say`The STFT of that source uses the same one-thousand-two-hundred-sample window, so it again has six hundred and one bins at twenty hertz.`,
      show`The sine stack compresses into a spectrum on the right: amber magnitude bars and a violet phase mark. The name STFT · 601 bins · 20 Hz appears above it.``75%`((s) => {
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
        const name = label("STFT · 601 bins · 20 Hz", INK, 18).moveTo([5.0, 1.0]);
        const win = label("same window 1,200", DIM, 16).moveTo([5.0, 0.55]);
        stft = m.VGroup(bars, phase, name, win);
        s.play(m.FadeIn(bars, { lagRatio: 0.08 }), m.Create(phase), m.FadeIn(name, win));
      }),

      paragraph`For each bin the head keeps three numbers — log magnitude and the cosine and sine of the phase — one thousand eight hundred and three features for the trunk. Bins above the five kilohertz cut have no source.`({
        sources: [NOTES, CODE, MODEL, ARCH],
      }),
      say`Each bin gives three features: log magnitude, cosine of phase and sine of phase. That makes one thousand eight hundred and three features for the trunk.`,
      show`The seeded-phase note leaves. Under the spectrum, a chip: 3 × 601 = 1,803 → trunk.``40%`((s) => {
        s.play(source.animate.setOpacity(0.2));
        const box = greyBox(5.0, -2.35, 3.6, 0.9, 0.4);
        const t = label("3 × 601 = 1,803 → trunk", ENERGY, 18).moveTo([5.0, -2.35]);
        const feat = m.VGroup(box, t);
        s.play(m.FadeIn(feat));
        stft = m.VGroup(stft, feat);
      }),
    ];
  },
});
