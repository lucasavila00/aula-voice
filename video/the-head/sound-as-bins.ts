import { AulaChapter, m, say, show } from "@beff/aula";
import { paragraph } from "@beff/aula-method";

import { type Box, DIM, label, TOKEN, WAVE } from "../shared/look.ts";
import { ALL_BINS, bins, binX, head, samples, sumOfBins } from "./frame.ts";

const TOP: Box = { left: -6.2, right: 6.2, bottom: 0.9, top: 2.6 };
const LOW: Box = { left: -6.2, right: 6.2, bottom: -1.9, top: 0.1 };
const PEAK = 0.43;
/** The three strongest bins near the pitch and its double: 200, 400 and 240 Hz. */
const PICKED = [5, 10, 6];

export default AulaChapter({
  id: "sound-as-bins",
  heading: say`A sound is a set of bins`,
  metaphor: "a row of bars over a wave: each bar that lights up adds its own wave.",
  camera: "drift",
  timeline: () => {
    const row = bins(head.output.vowel.harmonic_magnitude, TOP);
    const axis = m.VGroup(
      label("0 Hz", DIM, 28).moveTo([binX(TOP, 3), 0.5]),
      label("2,500 Hz", DIM, 28).moveTo([binX(TOP, 62), 0.5]),
      label("5,000 Hz", DIM, 28).moveTo([binX(TOP, 119), 0.5]),
    );
    const one = samples(sumOfBins(PICKED.slice(0, 1)), LOW, PEAK, TOKEN);
    const two = samples(sumOfBins(PICKED.slice(0, 2)), LOW, PEAK, TOKEN);
    const three = samples(sumOfBins(PICKED), LOW, PEAK, TOKEN);
    const all = samples(sumOfBins(ALL_BINS), LOW, PEAK);
    const lit = (i: number) => {
      const bar = row.split()[PICKED[i] ?? 0];
      if (!bar) throw new Error("the row has 126 bins");
      return bar.animate.setFill(TOKEN, { opacity: 1 });
    };
    return [
      paragraph`The head writes a strength and an angle for each of 301 bins.`({
        sources: ["../README.md", "../src/aula_voice/model.py", "the-head/head.json"],
      }),
      say`The head does not write the samples directly, it writes bins.`,
      show`a row of thin white bars grows from left to right``60%`((s) => {
        s.play(m.LaggedStart(...row.split().map((b) => m.GrowFromEdge(b, m.DOWN)), { lagRatio: 0.02 }));
      }),
      say`Each bin is one frequency, and there are three hundred one of them, forty hertz apart.`,
      show`three frequencies come in under the bars``40%`((s) => {
        s.play(m.FadeIn(axis));
      }),
      say`The height of a bar is the strength of its bin.`,

      paragraph`Each bin adds one plain wave, and all of them together make the sound of the frame.`({
        sources: ["../src/aula_voice/model.py", "the-head/head.json"],
      }),
      say`One bin alone makes one plain wave.`,
      show`one bar turns blue, and its smooth wave is drawn under the row``40%`((s) => {
        s.play(lit(0), m.Create(one));
      }),
      say`A second bin adds its own wave to it, and then a third.`,
      show`two more bars turn blue, and each time the wave changes its shape``50%`((s) => {
        s.play(lit(1), m.ReplacementTransform(one, two));
        s.play(lit(2), m.ReplacementTransform(two, three));
      }),
      say`With all the bins, the wave is the vowel.`,
      show`every bar lights up, and the wave takes its full shape and turns white``60%`((s) => {
        s.play(row.animate.setFill(TOKEN, { opacity: 1 }));
        s.play(row.animate.setFill(WAVE, { opacity: 0.9 }), m.ReplacementTransform(three, all));
      }),
    ];
  },
});
