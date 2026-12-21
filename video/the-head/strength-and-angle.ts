import { AulaChapter, m, say, show } from "@beff/aula";
import { paragraph } from "@beff/aula-method";

import { type Box, DIM, label, PITCH, TOKEN, WAVE } from "../shared/look.ts";
import { bins, binX, head } from "./frame.ts";

const ROW: Box = { left: -6.2, right: 6.2, bottom: -1.4, top: 1.8 };
const RADIUS = 1.25;
const { harmonic } = head;

/** A circle with an arrow at `angle`. */
function dial(x: number, angle: number, color: string) {
  const center: m.Point = [x, 0.7];
  const circle = m.Circle({ radius: RADIUS, color: DIM, strokeWidth: 2 }).moveTo(center);
  const tip: m.Point = [x + RADIUS * Math.cos(angle), 0.7 + RADIUS * Math.sin(angle)];
  return { center, circle, arrow: m.Arrow(center, tip, { buff: 0, color, strokeWidth: 7 }) };
}

export default AulaChapter({
  id: "strength-and-angle",
  heading: say`Strength and angle`,
  metaphor: "the amber bars are cut into the shape of the vowel, then one bar opens into a turning arrow.",
  camera: "drift",
  timeline: () => {
    const before = bins(head.source.magnitude, ROW, PITCH);
    const after = bins(head.output.vowel.harmonic_magnitude, ROW);
    const axis = m.VGroup(
      label("0 Hz", DIM, 28).moveTo([binX(ROW, 3), -1.75]),
      label("2,500 Hz", DIM, 28).moveTo([binX(ROW, 62), -1.75]),
      label("5,000 Hz", DIM, 28).moveTo([binX(ROW, 119), -1.75]),
    );
    const source = dial(-4.2, harmonic.this.source_angle, PITCH);
    const turn = dial(0, harmonic.this.trunk_angle, TOKEN);
    const output = dial(4.2, harmonic.this.output_angle, WAVE);
    const names = [
      label("source", PITCH).moveTo([-4.2, -1.0]),
      label("blocks", TOKEN).moveTo([0, -1.0]),
      label("bin", WAVE).moveTo([4.2, -1.0]),
    ] as const;
    const plus = label("+", "#FFFFFF", 56).moveTo([-2.1, 0.7]);
    const equals = label("=", "#FFFFFF", 56).moveTo([2.1, 0.7]);
    const turns = label("7.6 turns", PITCH).moveTo([-4.2, -1.55]);
    const still = label("5 degrees", TOKEN).moveTo([0, -1.55]);
    const trunkStep = harmonic.next.trunk_angle - harmonic.this.trunk_angle;
    const high = m
      .Rectangle({ width: ROW.right - binX(ROW, 64.5), height: 3.4, color: TOKEN, strokeWidth: 0 })
      .setFill(TOKEN, { opacity: 0.25 })
      .moveTo([(ROW.right + binX(ROW, 64.5)) / 2, 0.2]);
    const again = bins(head.output.vowel.harmonic_magnitude, ROW);
    return [
      paragraph`The blocks give each bin a new strength, and the strengths make the vowel.`({
        sources: ["../README.md", "../src/aula_voice/model.py", "the-head/head.json"],
      }),
      say`The source came in with even peaks.`,
      show`the row of amber bars is on screen, with its frequencies``40%`((s) => {
        s.play(m.FadeIn(before, axis));
      }),
      say`After the blocks, each bin has a strength of its own, and that shape is the vowel.`,
      show`the bars change their heights and turn white: high at the left, low in the middle, high again at the right``50%`((s) => {
        s.play(m.ReplacementTransform(before, after), { runTime: 1.8 });
      }),

      paragraph`A bin also has an angle, and below 2.5 kilohertz it is the angle of the source plus a turn from the blocks.`({
        sources: ["../README.md", "../src/aula_voice/model.py", "the-head/head.json"],
      }),
      say`A bin also needs an angle, the point where its wave starts.`,
      show`all bars leave but the one at 600 hertz, and it opens into a circle with a white arrow``60%`((s) => {
        const bar = after.split()[harmonic.this.bin];
        if (!bar) throw new Error("the row has 126 bins");
        s.play(m.FadeOut(...after.split().filter((b) => b !== bar), axis));
        s.play(m.FadeIn(output.circle), m.ReplacementTransform(bar, output.arrow), m.FadeIn(names[2]));
      }),
      say`That angle is the angle of the source, plus a turn from the blocks.`,
      show`a circle with an amber arrow and one with a blue arrow come in at the left, joined by a plus and an equals sign``40%`((s) => {
        s.play(m.FadeIn(source.circle, source.arrow, names[0]));
        s.play(m.FadeIn(plus, turn.circle, turn.arrow, names[1], equals));
      }),

      paragraph`From one frame to the next the source turns 7.6 times, and the blocks change their turn by 5 degrees.`({
        sources: ["../src/aula_voice/model.py", "the-head/head.json"],
      }),
      say`On the way to the next frame, the arrow of the source goes around more than seven times.`,
      show`the amber arrow spins, the white arrow spins with it, and the count of the turns comes in``40%`((s) => {
        const angle = harmonic.source_step;
        s.play(
          m.Rotate(source.arrow, angle, { aboutPoint: source.center }),
          m.Rotate(output.arrow, angle, { aboutPoint: output.center }),
          { runTime: 3 },
        );
        s.play(m.FadeIn(turns));
      }),
      say`The turn from the blocks moves by only five degrees.`,
      show`the blue arrow moves by a hair, and the size of that move comes in under it``50%`((s) => {
        s.play(
          m.Rotate(turn.arrow, trunkStep, { aboutPoint: turn.center }),
          m.Rotate(output.arrow, trunkStep, { aboutPoint: output.center }),
          m.FadeIn(still),
        );
      }),
      say`So the source does the fast part, and the network learns only the slow part.`,

      paragraph`Above 2.5 kilohertz the blocks give the whole angle.`({
        sources: ["../docs/model.md", "../src/aula_voice/model.py"],
      }),
      say`Above two and a half kilohertz the source does not help with the angle.`,
      show`the circles leave, and the row of white bars returns with its right half tinted blue``50%`((s) => {
        s.play(
          m.FadeOut(source.circle, source.arrow, turn.circle, turn.arrow, output.circle, output.arrow),
          m.FadeOut(...names, plus, equals, turns, still),
        );
        s.play(m.FadeIn(again, axis, high));
      }),
      say`For those bins, the blocks give the angle alone.`,
    ];
  },
});
