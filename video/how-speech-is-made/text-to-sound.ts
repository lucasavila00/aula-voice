import { AulaChapter, m, say, show } from "@beff/aula";
import { paragraph } from "@beff/aula-method";

import { type Box, DIM, label, WAVE } from "../shared/look.ts";
import { evenStrip, plain, SENTENCE, strip, wave, xAt } from "../shared/speech.ts";
import { curvesOf, names, stripRow } from "./rows.ts";

const CENTRE: Box = { left: -6.2, right: 6.2, bottom: -0.6, top: 0.2 };

export default AulaChapter({
  id: "text-to-sound",
  heading: say`From text to sound`,
  metaphor: "the whole way on one time line: letters, tiles, curves and the wave.",
  camera: "push-in",
  timeline: () => {
    const big = wave(plain.peak, { left: -6.2, right: 6.2, bottom: -0.6, top: 1.9 }, WAVE);
    const first = wave(plain.peak, { left: -6.2, right: 6.2, bottom: 0.6, top: 2.2 }, WAVE);
    const second = wave(plain.peak, { left: -6.2, right: 6.2, bottom: -1.8, top: -0.2 }, WAVE);
    const box = { left: -6.2, right: 6.2, bottom: 0, top: 0 };
    const frame = m
      .Rectangle({ width: xAt(box, 1) - xAt(box, 0), height: 2.8, color: DIM, strokeWidth: 0 })
      .setFill(DIM, { opacity: 0.6 })
      .moveTo([xAt(box, 51.5), 0.65]);
    const samples = label("300 samples").moveTo([xAt(box, 51.5), 2.45]);
    const sentence = m.Text(SENTENCE, { fontSize: 40 }).moveTo([0, 1.6]);
    const even = evenStrip(plain.tokens, CENTRE);
    const stretched = strip(plain.tokens, CENTRE);
    const timed = stripRow();
    const name = names();
    const { pitch, voicing, energy } = curvesOf(plain);
    const last = wave(plain.peak, { left: -6.2, right: 6.2, bottom: -0.9, top: 2.1 }, WAVE);
    return [
      paragraph`Each frame becomes 300 samples, and the same tokens always give the same wave.`({
        sources: ["../README.md", "../src/aula_voice/model.py"],
      }),
      say`The head turns each frame into three hundred samples of sound.`,
      show`the wave of the sentence is on screen, and one thin frame of it lights up with its count``50%`((s) => {
        s.play(m.FadeIn(big));
        s.play(m.FadeIn(frame, samples));
      }),
      say`Nothing in the model is random, so the same tokens give the same wave on every run.`,
      show`the wave moves up, and a second wave with exactly the same shape is drawn under it``70%`((s) => {
        s.play(m.FadeOut(frame, samples), m.ReplacementTransform(big, first));
        s.play(m.Create(second, { runTime: 2 }));
      }),

      paragraph`Letters become tokens, tokens get lengths, the time line gets curves, and the head writes the wave.`({
        sources: ["recap"],
      }),
      say`The letters become tokens, and each token gets a length.`,
      show`the sentence comes back, a strip of equal tiles appears under it, and the tiles stretch to their lengths``80%`((s) => {
        s.play(m.FadeOut(first, second), m.FadeIn(sentence, even));
        s.play(m.ReplacementTransform(even, stretched));
      }),
      say`The time line gets pitch, voicing and energy.`,
      show`the sentence leaves, and the three curves are drawn over the strip``80%`((s) => {
        s.play(m.FadeOut(sentence), m.ReplacementTransform(stretched, timed), m.FadeIn(name.pitch, name.voicing, name.energy));
        s.play(m.Create(pitch), m.FadeIn(voicing), m.Create(energy));
      }),
      say`The head turns them into sound.`,
      show`the rows close together into the white wave``80%`((s) => {
        s.play(
          m.FadeOut(name.pitch, name.voicing, name.energy),
          m.FadeOut(pitch, voicing, energy, timed),
          m.Create(last),
        );
      }),
    ];
  },
});
