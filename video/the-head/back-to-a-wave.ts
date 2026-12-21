import { AulaChapter, m, say, show } from "@beff/aula";
import { paragraph } from "@beff/aula-method";

import { type Box, DIM, label, PITCH, WAVE } from "../shared/look.ts";
import { bins, head, samples, sentenceWave } from "./frame.ts";

const UNIT = 12 / 1200;
const [before, own, after] = head.istft.frames;
const PEAK = 0.43;
const slotOf = (start: number, y: number): Box => {
  const left = -6 + (start - (before?.start ?? 0)) * UNIT;
  return { left, right: left + 600 * UNIT, bottom: y - 0.55, top: y + 0.55 };
};
const FINAL: Box = { left: -1.5, right: 1.5, bottom: -1.8, top: -0.8 };
const ROW: Box = { left: -6.2, right: 6.2, bottom: -1.2, top: 1.6 };

/** The Hann window over a piece of wave: it rises from zero and falls back. */
const faded = (values: readonly number[]) =>
  values.map((value, n) => value * Math.sin((Math.PI * n) / values.length) ** 2);

export default AulaChapter({
  id: "back-to-a-wave",
  heading: say`Back to a wave`,
  metaphor: "three pieces of wave overlap like roof tiles, and the wave of one frame falls out of the middle.",
  camera: "push-in",
  timeline: () => {
    const row = bins(head.output.vowel.magnitude, { ...ROW, bottom: -0.6, top: 1.8 });
    const whole = own ? samples(own.frame_samples, { ...ROW, bottom: -0.6, top: 1.8 }, PEAK) : m.VGroup();
    const count = label("600 samples", WAVE, 36).moveTo([0, -1.3]);
    const ys = [2.15, 1.0, -0.15];
    const pieces = [before, own, after].map((frame, i) =>
      samples(faded(frame?.frame_samples ?? []), slotOf(frame?.start ?? 0, ys[i] ?? 0), PEAK, i === 1 ? WAVE : DIM),
    );
    const [first, middle, last] = pieces as [m.Mobject, m.Mobject, m.Mobject];
    const edges = m.VGroup(
      ...[-1.5, 1.5].map((x) => m.DashedLine([x, 2.7], [x, -1.95], { color: PITCH, strokeWidth: 3 })),
    );
    const final = samples(head.istft.output, FINAL, PEAK);
    const sound = sentenceWave(ROW);
    const source = bins(head.source.magnitude, ROW, PITCH);
    const shaped = bins(head.output.vowel.magnitude, ROW);
    const vowel = samples(head.istft.output, ROW, PEAK);
    return [
      paragraph`The bins of one frame become 600 samples, two frames long.`({
        sources: ["../README.md", "../src/aula_voice/model.py", "the-head/head.json"],
      }),
      say`An inverse Fourier transform turns the bins back into a wave.`,
      show`the row of white bars is on screen, and it closes into one line, the wave of the vowel``60%`((s) => {
        s.play(m.FadeIn(row));
        s.play(m.FadeOut(row), m.Create(whole));
      }),
      say`It is six hundred samples long, twice the length of a frame.`,
      show`the count of the samples comes in under the wave``40%`((s) => {
        s.play(m.FadeIn(count));
      }),

      paragraph`Each piece fades in and out, the pieces overlap, and their sum is the wave.`({
        sources: ["../README.md", "../src/aula_voice/model.py", "the-head/head.json"],
      }),
      say`So the pieces of neighbour frames overlap, and each one fades in and fades out.`,
      show`the wave shrinks into the middle of three pieces, one for each frame, each lower and further right than the last``60%`((s) => {
        s.play(m.FadeOut(count), m.ReplacementTransform(whole, middle));
        s.play(m.FadeIn(first), m.FadeIn(last));
      }),
      say`Where they overlap, the head adds them, and the frame has its three hundred samples.`,
      show`two dashed lines mark the frame across the three pieces, and their sum is drawn below, between the lines``50%`((s) => {
        s.play(m.FadeIn(edges));
        s.play(m.Create(final));
      }),

      paragraph`The pitch makes the source, the blocks shape it, and the bins become the wave.`({
        sources: ["recap"],
      }),
      say`The pitch gives the head a source.`,
      show`the pieces leave, and the row of even amber bars comes in``60%`((s) => {
        s.play(m.FadeOut(first, middle, last, edges, final), m.FadeIn(source));
      }),
      say`Eight blocks give each bin a strength and a turn, and add a little noise.`,
      show`the amber bars take the heights of the vowel and turn white``50%`((s) => {
        s.play(m.ReplacementTransform(source, shaped), { runTime: 1.5 });
      }),
      say`The bins become a wave, and frame after frame the waves become speech.`,
      show`the bars close into the wave of the frame, and it shrinks into the wave of the whole sentence``40%`((s) => {
        s.play(m.FadeOut(shaped), m.FadeIn(vowel));
        s.play(m.FadeOut(vowel, { scale: 0.1 }), m.FadeIn(sound));
      }),
    ];
  },
});
