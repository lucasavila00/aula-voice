import { defineChapter, m, say, show } from "@beff/aula";

import { arrow, chip, DIM, INK, label, paragraph, PITCH, TOKEN, WAVE } from "./kit.ts";

const NOTES = "02-the-body/notes.md";
const CODE = "../src/aula_voice/model.py";
const V1 = "01-how-speech-is-made/notes.md";

export default defineChapter({
  heading: "In short",
  metaphor: "one strip from tokens to the one-hundred-ninety-two-number body input that feeds the head.",
  rows: () => {
    return [
      paragraph`The body is everything before the head. Expand copies each token across its frames. Frame transformer A predicts pitch, voicing and energy. Frame transformer B — the acoustic stack — writes the body input: one hundred ninety-two numbers per frame for the head.`({
        sources: [NOTES, CODE, V1],
      }),
      say`Here is the body in short.`,
      show`Four chips in a row: Expand, A, B, body input 192. Arrows join them.``50%`((s) => {
        const e = chip("Expand", "frame timeline", -5.0, 0.5, TOKEN);
        const a = chip("A", "three curves", -1.7, 0.5, PITCH);
        const b = chip("B", "acoustic stack", 1.6, 0.5, INK);
        const h = chip("body input", "192 / frame", 5.0, 0.5, WAVE);
        const a1 = arrow([-3.4, 0.5], [-3.3, 0.5], DIM, 2);
        const a2 = arrow([-0.1, 0.5], [0.0, 0.5], DIM, 2);
        const a3 = arrow([3.2, 0.5], [3.4, 0.5], DIM, 2);
        s.play(m.FadeIn(e, a, b, h));
        s.play(m.GrowArrow(a1), m.GrowArrow(a2), m.GrowArrow(a3));
      }),
      say`Expand copies each token across its frames. A predicts the three curves. B writes the body input.`,
      say`The next video opens the head that turns that body input and those curves into the wave.`,
      show`A note under the strip: next → the head.``25%`((s) => {
        const tip = label("next → the head", DIM, 20).moveTo([0, -1.5]);
        s.play(m.FadeIn(tip));
      }),
    ];
  },
});
