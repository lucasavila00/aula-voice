import { AulaChapter, m, say, show } from "@beff/aula";

import { arrow, chip, DIM, INK, label, paragraph, PITCH, TOKEN, WAVE } from "./kit.ts";

const NOTES = "02-the-body/notes.md";
const CODE = "../src/aula_voice/model.py";

export default AulaChapter({
  id: "in-short",
  heading: say`In short`,
  metaphor: "one strip from tokens to the one-hundred-ninety-two-number body input that feeds the head.",
  camera: "off",
  timeline: () => {
    return [
      paragraph`The body is everything before the head. Tokens go through the text encoder; durations set lengths; Expand builds the frame timeline. Frame transformer A predicts pitch, voicing and energy. Frame transformer B writes the body input: one hundred ninety-two numbers per frame for the head.`({
        sources: [NOTES, CODE],
      }),
      say`Three steps lead to the body input: Expand, A and B.`,
      show`Four chips in a row: Expand, A, B, body input 192. Arrows join them.``50%`((s) => {
        const e = chip("Expand", "frame timeline", -5.0, 0.5, TOKEN);
        const a = chip("A", "three curves", -1.7, 0.5, PITCH);
        const b = chip("B", "mix → 192", 1.6, 0.5, INK);
        const h = chip("body input", "192 / frame", 5.0, 0.5, WAVE);
        const a1 = arrow([-3.4, 0.5], [-3.3, 0.5], DIM, 2);
        const a2 = arrow([-0.1, 0.5], [0.0, 0.5], DIM, 2);
        const a3 = arrow([3.2, 0.5], [3.4, 0.5], DIM, 2);
        s.play(m.FadeIn(e, a, b, h));
        s.play(m.GrowArrow(a1), m.GrowArrow(a2), m.GrowArrow(a3));
      }),
      say`Expand copies each token across its frames, A predicts the three curves, and B writes the body input.`,
      say`The head reads that body input and the three curves to write the wave.`,
      show`An arrow from the body input chip down into a dim head chip.``25%`((s) => {
        const into = arrow([5.0, -0.15], [5.0, -0.55], DIM, 2);
        const head = chip("head", "", 5.0, -1.0, DIM);
        s.play(m.GrowArrow(into), m.FadeIn(head));
      }),
    ];
  },
});
