import { AulaChapter, embed, m, say, show } from "@beff/aula";
import { paragraph } from "@beff/aula-method";

import { type Box, label, NOISE, WAVE } from "../shared/look.ts";
import { head, samples, sentenceWave } from "./frame.ts";
import noiseClip from "./samples/head-aperiodic.wav";
import tonedClip from "./samples/head-harmonic.wav";
import wholeClip from "./samples/head-whole.wav";

const TOP: Box = { left: -6.2, right: 6.2, bottom: 0.5, top: 2.1 };
const LOW: Box = { left: -6.2, right: 6.2, bottom: -1.8, top: -0.2 };
const MIDDLE: Box = { left: -6.2, right: 6.2, bottom: -0.8, top: 1.6 };

export default AulaChapter({
  id: "the-noise-part",
  heading: say`The noise part`,
  metaphor: "two waves on one scale, a tall white one and a thin pink one, that slide into one.",
  camera: "breathe",
  timeline: () => {
    const noise = samples(head.noise.samples, MIDDLE, 3.6, NOISE);
    const fixed = label("fixed noise", NOISE, 36).moveTo([0, 2.25]);
    const main = sentenceWave(TOP, head.curves.peak_harmonic);
    const thin = sentenceWave(LOW, head.curves.peak_aperiodic, NOISE);
    const mainName = label("main part", WAVE).moveTo([-5.4, 2.4]);
    const thinName = label("noise part", NOISE).moveTo([-5.4, -0.2]);
    const whole = sentenceWave(MIDDLE);
    return [
      paragraph`The head has a third output for each bin: the strength of a fixed noise.`({
        sources: ["../README.md", "../docs/model.md", "../src/aula_voice/model.py"],
      }),
      say`The blocks give one more number for each bin, the strength of a noise.`,
      show`a jagged pink line is drawn across the screen``50%`((s) => {
        s.play(m.Create(noise, { runTime: 2 }));
      }),
      say`This noise is not random, it is a fixed list of numbers.`,
      show`the name "fixed noise" comes in over the line``50%`((s) => {
        s.play(m.FadeIn(fixed));
      }),
      say`So the same text always gives the same sound.`,

      paragraph`The noise part of this sentence is about 25 times smaller than the main part.`({
        sources: ["../src/aula_voice/head_inside.py", "the-head/head.json"],
      }),
      say`This is the sentence with the main part alone.`,
      show`the pink line leaves, and the white wave of the main part comes in at the top``20%`((s) => {
        s.play(m.FadeOut(noise, fixed), m.FadeIn(main, mainName));
      }),
      embed`the clip with the main part plays over its wave`(tonedClip),
      say`This is the noise part alone, from the same sentence.`,
      show`a very thin pink wave comes in under the white one, on the same scale``20%`((s) => {
        s.play(m.FadeIn(thin, thinName));
      }),
      embed`the clip with the noise part plays over its wave`(noiseClip),
      say`Its peak is about twenty-five times smaller.`,

      paragraph`The head adds the two parts.`({
        sources: ["../README.md", "../src/aula_voice/model.py", "the-head/head.json"],
      }),
      say`The head adds the two, bin by bin, and this is the whole sound.`,
      show`the two waves slide into each other and become one``50%`((s) => {
        s.play(m.FadeOut(mainName, thinName));
        s.play(m.ReplacementTransform(main, whole), m.FadeOut(thin, { shift: m.UP }));
      }),
      embed`the clip of the whole sentence plays over its wave`(wholeClip),
      say`Now each bin of the frame is ready.`,
    ];
  },
});
