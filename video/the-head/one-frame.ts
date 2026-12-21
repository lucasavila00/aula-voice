import { AulaChapter, m, say, show } from "@beff/aula";
import { paragraph } from "@beff/aula-method";

import { type Box, DIM, ENERGY, label, midY, part, PITCH, VOICING } from "../shared/look.ts";
import { FRAME, frameX, grid, head, samples, sentenceWave, SPAN } from "./frame.ts";

const ROW: Box = { left: -6.2, right: 6.2, bottom: -0.6, top: 1.8 };
const OUT: Box = { left: 2.6, right: 6.2, bottom: -0.3, top: 1.5 };

export default AulaChapter({
  id: "one-frame",
  heading: say`One frame of sound`,
  metaphor: "a thin slice of the wave is lifted out and opened.",
  camera: "push-in",
  timeline: () => {
    const sound = sentenceWave(ROW);
    const width = (ROW.right - ROW.left) / SPAN;
    const slice = m
      .Rectangle({ width: width * 2, height: 2.6, color: PITCH, strokeWidth: 3 })
      .setFill(PITCH, { opacity: 0.35 })
      .moveTo([ROW.left + width, midY(ROW)]);
    const word = label("vowel of eight", PITCH).moveTo([frameX(ROW, FRAME), 2.25]);
    const numbers = grid(head.input.hidden[3] ?? [], [-4.6, 0.95], 0.17, 16);
    const three = m.VGroup(
      ...[PITCH, VOICING, ENERGY].map((color, i) =>
        m.Square({ sideLength: 0.3, strokeWidth: 0, color }).setFill(color, { opacity: 0.9 }).moveTo([-5 + i * 0.4, -0.75]),
      ),
    );
    const inName = label("195 numbers").moveTo([-4.6, -1.4]);
    const box = part("head", [-0.4, 0.6], 2.4, 1.2);
    const into = m.Arrow([-3.3, 0.6], [-1.7, 0.6], { color: DIM, buff: 0.05 });
    const outOf = m.Arrow([0.9, 0.6], [2.4, 0.6], { color: DIM, buff: 0.05 });
    const piece = samples(head.istft.output, OUT, 0.45);
    const outName = label("300 samples").moveTo([4.4, -1.4]);
    return [
      paragraph`The head writes the wave one frame at a time.`({
        sources: ["../README.md", "../src/aula_voice/model.py", "the-head/head.json"],
      }),
      say`This is the wave of a short sentence, at about eight steps a second.`,
      show`the white wave of the sentence is drawn from left to right``40%`((s) => {
        s.play(m.Create(sound, { runTime: 2 }));
      }),
      say`The head of the model wrote it, and it works on frames of twelve and a half milliseconds.`,
      show`a thin amber slice crosses the wave from its left end and stops on the vowel of "eight"``50%`((s) => {
        s.play(m.FadeIn(slice));
        s.play(slice.animate.moveTo([frameX(ROW, FRAME), midY(ROW)]), { runTime: 1.8 });
      }),
      say`Follow one frame, in the vowel of the word eight.`,
      show`a name comes in over the slice``60%`((s) => {
        s.play(m.FadeIn(word));
      }),

      paragraph`For one frame the head reads 195 numbers and gives 300 samples.`({
        sources: ["../README.md", "../src/aula_voice/model.py", "the-head/head.json"],
      }),
      say`For this frame the head gets one hundred ninety-two numbers from the body.`,
      show`the wave leaves, the slice opens into a block of blue cells at the left, and a box with the name "head" comes in``60%`((s) => {
        s.play(m.FadeOut(sound, word), m.ReplacementTransform(slice, numbers));
        s.play(m.FadeIn(box), m.GrowArrow(into));
      }),
      say`It also gets three more, the pitch, the voicing and the energy.`,
      show`an amber, a purple and a green cell come in under the block, and the count of all the cells``50%`((s) => {
        s.play(m.LaggedStart(...three.split().map((c) => m.FadeIn(c, { scale: 0.5 })), { lagRatio: 0.4 }));
        s.play(m.FadeIn(inName));
      }),
      say`From these it makes the next three hundred samples of the wave.`,
      show`a piece of white wave is drawn at the right of the box, with its count``60%`((s) => {
        s.play(m.GrowArrow(outOf));
        s.play(m.Create(piece), m.FadeIn(outName));
      }),
    ];
  },
});
