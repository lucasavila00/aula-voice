import { defineChapter, m, say, show } from "@beff/aula";

import {
  binAxis,
  binCurve,
  binX,
  type Box,
  DIM,
  H,
  INK,
  label,
  LEVEL,
  paragraph,
  PHASE,
  phasorArrow,
  phasorDial,
  PITCH,
} from "./kit.ts";

const NOTES = "05-inside-the-head/notes.md";
const DATA = "05-inside-the-head/head.json";
const MODEL = "../src/aula_voice/model.py";
const CONFIG = "../src/aula_voice/config.py";

export default defineChapter({
  heading: "One harmonic, two frames",
  metaphor: "two dials, one for each frame, where the arrows of one bin turn",
  camera: "off",
  rows: () => {
    const TAU = 2 * Math.PI;
    const box: Box = { left: -5.5, right: 5.5, bottom: 1.45, top: 2.75 };
    /** One length scale for every arrow: the dial circle is length 1. */
    const U = 0.95;
    const c1: m.Point = [-3.3, -2.2];
    const c2: m.Point = [3.3, -2.2];
    const ARC_R = 0.42;
    const { this: h66, next: h67, high: hi66, high_next: hi67 } = H.harmonic;
    const tipAt = (c: m.Point, angle: number, r: number): m.Point => [c[0] + r * Math.cos(angle), c[1] + r * Math.sin(angle)];
    const pinkArc = (c: m.Point, start: number, angle: number, r = ARC_R, opacity = 1): m.Mobject =>
      m.Arc({ radius: r, startAngle: start, angle, arcCenter: c }).setStroke(PHASE, { width: 4, opacity });
    /** A label place on the ray at `angle`, just outside the square around the dial. */
    const outside = (c: m.Point, angle: number, gap = 0.3): m.Point =>
      tipAt(c, angle, (U + gap) / Math.max(Math.abs(Math.cos(angle)), Math.abs(Math.sin(angle))));
    /** The place of the label of a pink arc: outside the dial, on the middle of the arc. */
    const arcTag = (c: m.Point, start: number, angle: number): m.Point => outside(c, start + angle / 2, 0.5);
    /** The place of the length label of an arrow: past its tip, or beside a tip inside the dial. */
    const lengthTag = (c: m.Point, angle: number, length: number): m.Point =>
      length * U > U + 0.1 ? tipAt(c, angle, length * U + 0.35) : tipAt(tipAt(c, angle, length * U), angle + Math.PI / 2, 0.32);
    const num = (v: number): string => (v < 0 ? "\u2212" : "") + Math.abs(v).toFixed(2);
    /** The white mark on bin `b`, with its label and the line that drops to the dial of frame 66. */
    const binMark = (b: number, text: string): m.Mobject => {
      const x = binX(box, b);
      const tick = m.Line([x, box.bottom], [x, box.top + 0.1]).setStroke(INK, { width: 3, opacity: 1 });
      const name = label(text, INK, 18).moveTo([x + 0.95, box.top + 0.3]);
      const drop = m.DashedLine([x, box.bottom - 0.4], [c1[0], c1[1] + U + 0.08], { numDashes: 14 }).setStroke(INK, { width: 1.5, opacity: 0.6 });
      return m.VGroup(tick, name, drop);
    };

    let mark: m.Mobject;
    let amber66: m.Mobject;
    let arc66: m.Mobject;
    let blue66: m.Mobject;
    let amber67: m.Mobject;
    let turns: m.Mobject;
    let ghost: m.Mobject;
    let arc67: m.Mobject;
    let blue67: m.Mobject;

    return [
      paragraph`In a bin below the edge, the source gives a phasor: an arrow of length one at the phase of the source.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`Take bin fifteen, at six hundred hertz, the third harmonic of our frame.`,
      show`The bin axis with the blue curve of frame 66 runs along the top; a white mark on bin 15 drops a line to a dial at the lower left.``40%`((s) => {
        const axis = binAxis(box);
        const curve = binCurve(H.output.vowel.log_magnitude, box, -5.5, 3.5, LEVEL);
        const curveName = label("frame 66", LEVEL, 18).moveTo([box.right - 0.5, box.top + 0.3]);
        s.play(m.FadeIn(axis), m.Create(curve), m.FadeIn(curveName));
        mark = binMark(H.harmonic.this.bin, "bin 15 \u00b7 600 Hz");
        const dial = phasorDial(c1, U);
        const dialName = label("frame 66", DIM, 18).moveTo([c1[0] - 1.6, -3.55]);
        s.play(m.FadeIn(mark), m.Create(dial), m.FadeIn(dialName));
      }),
      say`The source gives this bin a phasor, an arrow of length one at the phase of the source.`,
      show`An amber arrow of length one appears on the dial at the real angle 0.87 radians.``30%`((s) => {
        amber66 = m.VGroup(
          phasorArrow(c1, h66.source_angle, U, PITCH),
          label("1", PITCH, 18).moveTo(outside(c1, h66.source_angle, 0.2)),
        );
        s.play(m.GrowArrow(amber66.submobjects[0]!), m.FadeIn(amber66.submobjects[1]!));
      }),

      paragraph`The trunk turns the source phasor by its own angle, and the magnitude sets the length of the output arrow.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`The trunk turns this arrow by its own angle, minus one point six radians.`,
      show`A pink arc sweeps clockwise from the amber arrow by the real 1.58 radians.``50%`((s) => {
        arc66 = m.VGroup(
          pinkArc(c1, h66.source_angle, h66.trunk_angle),
          label(num(h66.trunk_angle), PHASE, 18).moveTo(arcTag(c1, h66.source_angle, h66.trunk_angle)),
        );
        s.play(m.Create(arc66.submobjects[0]!), m.FadeIn(arc66.submobjects[1]!));
      }),
      say`The magnitude then sets its length, one point nine.`,
      show`A blue arrow grows along the end of the pink arc to the real length 1.92, at the angle minus 0.71 radians.``40%`((s) => {
        blue66 = m.VGroup(
          phasorArrow(c1, h66.output_angle, h66.magnitude * U, LEVEL),
          label(h66.magnitude.toFixed(2), LEVEL, 18).moveTo(lengthTag(c1, h66.output_angle, h66.magnitude)),
        );
        s.play(m.GrowArrow(blue66.submobjects[0]!), m.FadeIn(blue66.submobjects[1]!));
      }),

      paragraph`From one frame to the next, the source phase turns fast with F0, and the trunk's angle changes little.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`In the next frame, the source arrow of this harmonic turns about seven and a half times.`,
      show`A second dial for frame 67 appears at the lower right; its amber arrow starts at 0.87 radians, spins seven full turns, and goes on to the real angle minus 2.59 (about seven and a half turns).``100%`((s) => {
        const dial = phasorDial(c2, U);
        const dialName = label("frame 67", DIM, 18).moveTo([c2[0] - 1.6, -3.55]);
        const start = h66.source_angle;
        const rest = (((h67.source_angle - start) % TAU) + TAU) % TAU;
        const total = 7 + rest / TAU;
        const t = m.ValueTracker(0);
        const spin = m.alwaysRedraw(() => phasorArrow(c2, start + t.getValue() * TAU, U, PITCH));
        const count = m.alwaysRedraw(() => label(`${t.getValue().toFixed(2)} turns`, PITCH, 18).moveTo([c2[0] + 1.6, -3.55]));
        s.play(m.Create(dial), m.FadeIn(dialName), m.FadeIn(spin), m.FadeIn(count), { runTime: 0.6 });
        s.play(t.animate({ rateFunc: m.smooth }).setValue(total), { runTime: 3 });
        s.remove(spin, count);
        amber67 = m.VGroup(
          phasorArrow(c2, h67.source_angle, U, PITCH),
          label("1", PITCH, 18).moveTo(outside(c2, h67.source_angle, 0.2)),
        );
        turns = label(`${total.toFixed(2)} turns`, PITCH, 18).moveTo([c2[0] + 1.6, -3.55]);
        s.add(amber67, turns);
      }),
      say`The trunk's angle moves by only a quarter of a radian.`,
      show`The pink arc of frame 67 (real, minus 1.84 radians) appears next to a faint copy of the arc of frame 66 (minus 1.58), and the blue arrow of frame 67 grows to its real length 2.42.``50%`((s) => {
        ghost = pinkArc(c2, h67.source_angle, h66.trunk_angle, ARC_R - 0.14, 0.5);
        s.play(m.TransformFromCopy(arc66.submobjects[0]!, ghost));
        arc67 = m.VGroup(
          pinkArc(c2, h67.source_angle, h67.trunk_angle),
          label(num(h67.trunk_angle), PHASE, 18).moveTo(arcTag(c2, h67.source_angle, h67.trunk_angle)),
        );
        s.play(m.Create(arc67.submobjects[0]!), m.FadeIn(arc67.submobjects[1]!));
        blue67 = m.VGroup(
          phasorArrow(c2, h67.output_angle, h67.magnitude * U, LEVEL),
          label(h67.magnitude.toFixed(2), LEVEL, 18).moveTo(lengthTag(c2, h67.output_angle, h67.magnitude)),
        );
        s.play(m.GrowArrow(blue67.submobjects[0]!), m.FadeIn(blue67.submobjects[1]!));
      }),
      say`So the source carries the fast turn, and the trunk learns a small, smooth change.`,

      paragraph`From two thousand six hundred hertz up, the source phasor is fixed at angle zero, so the trunk's angle is the whole phase of the bin.`({
        sources: [NOTES, DATA, MODEL, CONFIG],
      }),
      say`The head drops the phase of the source in every bin from two thousand six hundred hertz up.`,
      show`The white mark moves to bin 80, at 3,200 Hz, to the right of the amber dashed line; on both dials the amber arrows go to angle zero.``40%`((s) => {
        s.play(m.FadeOut(arc66, blue66, ghost, arc67, blue67, turns));
        const next = binMark(hi66.bin, "bin 80 \u00b7 3,200 Hz");
        const a66 = m.VGroup(phasorArrow(c1, hi66.source_angle, U, PITCH), label("1", PITCH, 18).moveTo(tipAt(c1, hi66.source_angle, U + 0.3)));
        const a67 = m.VGroup(phasorArrow(c2, hi67.source_angle, U, PITCH), label("1", PITCH, 18).moveTo(tipAt(c2, hi67.source_angle, U + 0.3)));
        s.play(
          m.Transform(mark, next),
          m.Rotate(amber66.submobjects[0]!, hi66.source_angle - h66.source_angle, { aboutPoint: c1 }),
          m.Rotate(amber67.submobjects[0]!, hi67.source_angle - h67.source_angle, { aboutPoint: c2 }),
          m.Transform(amber66.submobjects[1]!, a66.submobjects[1]!),
          m.Transform(amber67.submobjects[1]!, a67.submobjects[1]!),
          { runTime: 1.5 },
        );
      }),
      say`There the phasor is always one, and the trunk's angle is the whole phase of the bin.`,
      show`Pink arcs and blue arrows appear on both dials at the real angles 1.65 and 1.53 radians, with the real lengths 0.58 and 2.16.``50%`((s) => {
        const parts: m.Mobject[] = [];
        for (const [c, h] of [
          [c1, hi66],
          [c2, hi67],
        ] as const) {
          parts.push(
            pinkArc(c, h.source_angle, h.trunk_angle),
            label(num(h.trunk_angle), PHASE, 18).moveTo(arcTag(c, h.source_angle, h.trunk_angle)),
          );
        }
        s.play(...parts.map((p, i) => (i % 2 === 0 ? m.Create(p) : m.FadeIn(p))));
        const blues: m.Mobject[] = [];
        const tags: m.Mobject[] = [];
        for (const [c, h] of [
          [c1, hi66],
          [c2, hi67],
        ] as const) {
          blues.push(phasorArrow(c, h.output_angle, h.magnitude * U, LEVEL));
          tags.push(label(h.magnitude.toFixed(2), LEVEL, 18).moveTo(lengthTag(c, h.output_angle, h.magnitude)));
        }
        s.play(...blues.map((b) => m.GrowArrow(b)), ...tags.map((t) => m.FadeIn(t)));
      }),
    ];
  },
});
