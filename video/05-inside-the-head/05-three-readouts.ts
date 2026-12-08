import { defineChapter, say, show } from "@beff/aula";

import { paragraph } from "./kit.ts";

const NOTES = "05-inside-the-head/notes.md";
const DATA = "05-inside-the-head/head.json";
const MODEL = "../src/aula_voice/model.py";

export default defineChapter({
  heading: "Three numbers for each bin",
  metaphor: "the channel column fans out into three curves over the frequency axis",
  camera: "push-in",
  rows: () => {
    return [
      paragraph`The output layer maps the two hundred fifty-six channels to nine hundred and three numbers, three for each of the three hundred and one bins.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`After the last block, a layer norm and a linear layer turn the two hundred fifty-six channels into nine hundred and three numbers.`,
      show`The white channel column (the real output of block 8 for frame 66) at the left fans out to the right into three stacked bin axes.``60%`,
      say`That is three numbers for each of the three hundred and one bins.`,

      paragraph`The first number of a bin is the log magnitude of its harmonic part, and its peaks sit on the harmonics of F0.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`The first number is the log magnitude of the bin, the level of its harmonic part.`,
      show`The blue log-magnitude curve of frame 66 (real) draws on the top axis from left to right.``100%`,
      say`Its peaks sit on the harmonics of F0, over the peaks of the source.`,
      show`The amber curve of the source appears faint under the blue curve on the same axis.``30%`,

      paragraph`The second number is a phase, an angle that the head adds to the source phase.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`The second number is a phase, an angle in radians that the head adds to the phase of the source.`,
      show`The pink phase curve of frame 66 (real) draws on the middle axis.``100%`,

      paragraph`The third number is the log magnitude of the aperiodic part; in this frame it is far smaller than the harmonic part.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`The third number is the log magnitude of the aperiodic part, the part made from noise.`,
      show`The coral aperiodic curve of frame 66 (real) draws on the bottom axis, on the same scale as the top axis.``100%`,
      say`In this frame its bins average about six thousandths, against about nine tenths for the harmonic part.`,
      show`A faint copy of the blue curve drops onto the bottom axis; the coral curve lies below it at almost every bin.``30%`,
    ];
  },
});
