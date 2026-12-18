import { AulaChapter, m, say, show } from "@beff/aula";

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

/** The level line above the stack: x on an octave scale, 1.8 units for each octave (schematic). */
const LEVEL_LEFT = -1.2;
const LEVEL_RIGHT = 3.2;
const LEVEL_BASE = 1.05;
const freqX = (kHz: number): number => 0.6 + 1.8 * Math.log2(kHz / 2.5);

export default AulaChapter({
  id: "the-source",
  heading: say`One frame: the source`,
  metaphor:
    "one pitch number becomes a short stack of harmonics, then three hundred and one spectrum bins the trunk can read.",
  camera: "off",
  timeline: () => {
    let pitchChip: m.Mobject;
    let source: m.Mobject;
    let stft: m.Mobject;
    const notes: m.Mobject[] = [];

    return [
      paragraph`Take one frame. Its pitch is a single number: log F0 against two hundred hertz, clamped so F0 stays between fifty and six hundred hertz. The head builds a harmonic source from that F0 alone — voicing and energy do not enter the source.`({
        sources: [NOTES, CODE, MODEL],
      }),
      say`Take one frame. Its pitch is a single number: log F0 against two hundred hertz.`,
      show`An amber chip labelled pitch fades in on the left: one number per frame, F0 in 50 to 600 Hz.``40%`((s) => {
        const box = greyBox(-4.8, 1.2, 3.2, 1.5, 0.25);
        const t = label("pitch → F0", PITCH).moveTo([-4.8, 1.45]);
        const d = label("50–600 Hz", DIM).moveTo([-4.8, 0.9]);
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
          m.VMobject().setPointsAsCorners(sinePoints(-1.2, 3.2, 0.2, amps[i]!, c)).setStroke(PITCH, {
            width: 2.5,
            opacity: 0.95 - i * 0.12,
          }),
        );
        source = m.VGroup(...waves);
        s.play(m.LaggedStart(...waves.map((w) => m.Create(w)), { lagRatio: 0.2, runTime: 2.2 }));
      }),

      paragraph`Every harmonic up to two and a half kilohertz is at full level. Above that the harmonics fade out on a smooth curve, and at five kilohertz they are gone. Above five kilohertz there is no source — a later stack of layers, the trunk, will invent that part of the sound.`({
        sources: [NOTES, CODE, MODEL],
      }),
      say`Every harmonic up to two and a half kilohertz has full level.`,
      show`Above the stack, an amber level line runs flat at full height to a dashed mark at 2.5 kHz.``40%`((s) => {
        const top = 1.65;
        const flat = m.Line([LEVEL_LEFT, top], [freqX(2.5), top]).setStroke(PITCH, { width: 3, opacity: 1 });
        const mark = m.DashedVMobject(m.Line([freqX(2.5), LEVEL_BASE - 0.1], [freqX(2.5), top + 0.1]), { numDashes: 6 })
          .setStroke(DIM, { width: 2, opacity: 1 });
        const markLabel = label("2.5 kHz full", PITCH).moveTo([freqX(2.5) - 0.2, 2.0]);
        s.play(m.Create(flat), m.Create(mark), m.FadeIn(markLabel));
        source = m.VGroup(source, flat, mark);
        notes.push(markLabel);
      }),
      say`Above that they fade out, and at five kilohertz they are gone.`,
      show`The level line falls on a smooth curve to zero at a solid mark at 5 kHz, then runs flat at zero.``60%`((s) => {
        const top = 1.65;
        const fall: m.Point[] = [];
        for (let i = 0; i <= 40; i++) {
          const x = i / 40;   // octaves above 2.5 kHz
          fall.push([freqX(2.5 * 2 ** x), LEVEL_BASE + (top - LEVEL_BASE) * (0.5 + 0.5 * Math.cos(Math.PI * x))]);
        }
        const curve = m.VMobject().setPointsAsCorners(fall).setStroke(PITCH, { width: 3, opacity: 1 });
        const zero = m.Line([freqX(5), LEVEL_BASE], [LEVEL_RIGHT, LEVEL_BASE]).setStroke(PITCH, { width: 3, opacity: 1 });
        const end = m.Line([freqX(5), LEVEL_BASE - 0.1], [freqX(5), top + 0.1]).setStroke(PITCH, { width: 3, opacity: 1 });
        const endLabel = label("5 kHz gone", PITCH).moveTo([freqX(5) + 0.2, 2.0]);
        s.play(m.Create(curve), m.Create(end), m.FadeIn(endLabel));
        s.play(m.Create(zero));
        source = m.VGroup(source, curve, zero, end);
        notes.push(endLabel);
      }),
      say`Above five kilohertz there is no source — a later stack of layers, the trunk, will invent that part of the sound.`,

      paragraph`The count of harmonics at full level is about twenty-five hundred divided by F0: about twelve at two hundred hertz, with about twelve more in the fade above them. Each harmonic starts at a fixed phase, so the same pitch curve always makes the same source wave.`({
        sources: [NOTES, CODE, MODEL, ARCH],
      }),
      say`At two hundred hertz about twelve harmonics have full level, and about twelve more fade out above them.`,
      show`Under the stack, a dim note: ~12 full + ~12 fading at 200 Hz.``30%`((s) => {
        const count = label("~12 full + ~12 fading at 200 Hz", DIM).moveTo([1.0, -0.9]);
        s.play(m.FadeIn(count));
        notes.push(count);
      }),
      say`Each harmonic starts at a fixed phase, so the same pitch curve always makes the same source.`,
      show`A dim note under the stack: fixed phases · same F0 → same source.``30%`((s) => {
        const tip = label("fixed phases · same F0 → same source", DIM).moveTo([1.0, -1.45]);
        s.play(m.FadeIn(tip));
        notes.push(tip);
      }),

      paragraph`The STFT of that source uses the same window as the inverse: six hundred samples, so again three hundred and one bins at forty hertz.`({
        sources: [NOTES, CODE, MODEL, ARCH],
      }),
      say`The STFT of that source uses the same six-hundred-sample window. So it again has three hundred and one bins at forty hertz.`,
      show`The sine stack compresses into a spectrum on the right: amber magnitude bars and a violet phase mark. The names STFT · 301 bins and 40 Hz · window 600 appear above it.``75%`((s) => {
        s.play(source.animate.fade(0.65), ...notes.map((n) => m.FadeOut(n)));
        const bars = m.VGroup(
          ...[0.95, 0.75, 0.55, 0.4, 0.28, 0.18].map((h, i) =>
            m
              .Rectangle({ width: 0.32, height: h })
              .setStroke(PITCH, { width: 0 })
              .setFill(PITCH, { opacity: 0.8 })
              .moveTo([4.0 + i * 0.4, -0.85 + h / 2]),
          ),
        );
        const phase = m
          .Arc({ radius: 0.55, startAngle: -0.5, angle: 1.4, arcCenter: [6.1, -0.45] })
          .setStroke(PHASE, { width: 3, opacity: 0.9 });
        const name = label("STFT · 301 bins", INK).moveTo([4.9, 1.1]);
        const win = label("40 Hz · window 600", DIM).moveTo([4.9, 0.62]);
        stft = m.VGroup(bars, phase, name, win);
        s.play(m.FadeIn(bars, { lagRatio: 0.08 }), m.Create(phase), m.FadeIn(name, win));
      }),

      paragraph`For each bin the head keeps three numbers — log magnitude and the cosine and sine of the phase — nine hundred and three features for the trunk. Bins above five kilohertz have no source.`({
        sources: [NOTES, CODE, MODEL, ARCH],
      }),
      say`Each bin gives three features: log magnitude, cosine of phase and sine of phase. That makes nine hundred and three features for the trunk.`,
      show`The seeded-phase note leaves. Under the spectrum, a chip: 3 × 301 = 903 → trunk.``40%`((s) => {
        s.play(source.animate.fade(0.43));
        const box = greyBox(4.5, -1.45, 4.2, 0.8, 0.25);
        const t = label("3 × 301 = 903 → trunk", ENERGY).moveTo([4.5, -1.45]);
        const feat = m.VGroup(box, t);
        s.play(m.FadeIn(feat));
        stft = m.VGroup(stft, feat);
      }),
    ];
  },
});
