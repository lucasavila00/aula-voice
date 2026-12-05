import { defineChapter, m, say, show } from "@beff/aula";

import { arrow, chip, DIM, INK, label, paragraph, PITCH, TOKEN, WAVE } from "./kit.ts";

const NOTES = "02-the-body/notes.md";
const CODE = "../src/aula_voice/model.py";
const MODEL = "../docs/model.md";

export default defineChapter({
  heading: "Frame transformer B",
  metaphor: "a second stack that mixes the frame timeline with the three curves into one hundred ninety-two numbers the head can read.",
  rows: () => {
    let path: m.Mobject;

    return [
      paragraph`Frame transformer B — also called the acoustic stack in the code — takes the frame timeline from Expand and the three curves from A. It mixes them into one vector of one hundred ninety-two numbers for each frame. That vector is the body input to the head. It is not the raw token embedding; the tokens already passed the encoder, Expand and A.`({
        sources: [NOTES, CODE, MODEL],
      }),
      say`Frame transformer B — also called the acoustic stack — takes the frame timeline and the three curves.`,
      show`Two chips on the left: Expand timeline, and pitch · voicing · energy. Arrows into a centre box: frame transformer B.``60%`((s) => {
        const t = chip("Expand timeline", "one state / frame", -4.8, 1.2, TOKEN);
        const c = chip("three curves", "pitch · voicing · energy", -4.8, -0.6, PITCH);
        const b = chip("frame transformer B", "acoustic stack", 1.0, 0.3, INK);
        const a1 = arrow([-3.15, 1.2], [-0.65, 0.6], DIM, 2);
        const a2 = arrow([-3.15, -0.6], [-0.65, 0.0], PITCH, 2);
        path = m.VGroup(t, c, b, a1, a2);
        s.play(m.FadeIn(t, c, b), m.GrowArrow(a1), m.GrowArrow(a2));
      }),
      say`It mixes them into one vector of one hundred ninety-two numbers for each frame.`,
      show`An arrow out of B into a chip: body input · 192 per frame.``40%`((s) => {
        const a = arrow([2.65, 0.3], [3.6, 0.3], WAVE, 3);
        const h = chip("body input", "192 per frame", 5.2, 0.3, WAVE);
        s.play(m.GrowArrow(a), m.FadeIn(h));
        path = m.VGroup(path, a, h);
      }),
      say`That vector is the body input to the head. It is not the raw token embedding.`,

      paragraph`So the body end to end is: tokens with a voice into the text encoder, durations, Expand to frames, frame transformer A for the three curves, frame transformer B for the one-hundred-ninety-two-number body input. The head receives that body input plus the three curves and writes the wave.`({
        sources: [NOTES, CODE, MODEL],
      }),
      say`So the body end to end is tokens, encoder, durations, Expand, A for the curves, B for the body input.`,
      show`A faint strip across the bottom: tokens → encoder → durations → Expand → A → B → 192.``40%`((s) => {
        const strip = label("tokens → encoder → durations → Expand → A → B → 192", DIM, 18).moveTo([0, -2.4]);
        s.play(m.FadeIn(strip));
      }),
      say`The head receives that body input plus the three curves and writes the wave.`,
      show`An amber arrow from the 192 end into a dim head chip on the right; a thin note: + three curves.``40%`((s) => {
        const head = chip("head", "wave out", 4.6, -1.2, DIM);
        const into = arrow([2.6, -1.2], [3.1, -1.2], DIM, 2);
        const tip = label("+ three curves", DIM, 16).moveTo([4.6, -2.0]);
        s.play(m.GrowArrow(into), m.FadeIn(head, tip));
      }),
    ];
  },
});
