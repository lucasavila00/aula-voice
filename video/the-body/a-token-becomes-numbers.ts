import { AulaChapter, m, say, show } from "@beff/aula";
import { paragraph } from "@beff/aula-method";

import { label, part, TOKEN } from "../shared/look.ts";
import {
  COLUMN_ROW,
  columns,
  COUNT,
  dots,
  FRAME_COLOR,
  frameValues,
  summed,
  TILE_ROW,
  tiles,
  tokenValues,
  voiceValues,
} from "./columns.ts";

export default AulaChapter({
  id: "a-token-becomes-numbers",
  heading: say`A token becomes numbers`,
  metaphor: "each tile opens into a tall column of cells.",
  camera: "push-in",
  timeline: () => {
    const row = tiles(TILE_ROW);
    const box = part("body", [0, 0.9], 7, 0.9);
    const out = columns(frameValues, { left: -4, right: 4, bottom: -1.7, top: 0 }, FRAME_COLOR);
    const open = columns(tokenValues, COLUMN_ROW);
    const more = dots(COUNT, COLUMN_ROW);
    const size = label("192 numbers", TOKEN, 28).moveTo([5.3, 0.15]);
    const voice = columns([voiceValues], { left: -6.1, right: -4.7, bottom: -1.35, top: 1.65 }, "#FFFFFF");
    const voiceName = label("voice", "#FFFFFF").moveTo([-5.4, 2.35]);
    const both = columns(summed, COLUMN_ROW);
    return [
      paragraph`The body turns the tokens of a word into one state for each frame of time.`({
        sources: ["../README.md", "../src/aula_voice/model.py", "the-body/body.json"],
      }),
      say`The word bread reaches the narrator as five tokens, one for each sound and one for the stress.`,
      show`five blue tiles with the symbols of "bread" come in, one after the other``40%`((s) => {
        s.play(m.LaggedStart(...row.split().map((t) => m.FadeIn(t, { shift: m.mul(m.DOWN, 0.3) })), { lagRatio: 0.3 }));
      }),
      say`This video follows them through the body of the model, up to the point where the sound begins.`,
      show`a box with the name "body" comes in under the tiles, and twenty thin white columns come out below it``60%`((s) => {
        s.play(m.FadeIn(box));
        s.play(m.FadeIn(out, { shift: m.mul(m.DOWN, 0.5) }));
      }),

      paragraph`Each token becomes a list of 192 numbers, and the voice has a list too.`({
        sources: ["../README.md", "../src/aula_voice/model.py", "the-body/body.json"],
      }),
      say`First, each token becomes a vector, a list of one hundred ninety-two numbers.`,
      show`the box and the white columns leave, and each tile opens downward into a tall blue column``60%`((s) => {
        s.play(m.FadeOut(box, out));
        s.play(
          m.LaggedStart(...open.split().map((c) => m.GrowFromEdge(c, m.UP)), { lagRatio: 0.2 }),
          m.FadeIn(more, size),
        );
      }),
      say`The voice of the narrator is a vector too.`,
      show`one white column with the name "voice" comes in at the left``50%`((s) => {
        s.play(m.FadeIn(voice, voiceName, { shift: m.mul(m.RIGHT, 0.5) }));
      }),
      say`The model adds the voice to every token, number by number.`,
      show`copies of the white column slide onto the five blue columns, and the cells of the columns change``60%`((s) => {
        const copies = open.split().map((column) => ({ copy: voice.copy(), at: column.getCenter() }));
        s.play(...copies.map(({ copy, at }) => copy.animate.moveTo(at)), { runTime: 1.5 });
        s.play(m.FadeOut(...copies.map(({ copy }) => copy)), m.ReplacementTransform(open, both));
      }),
    ];
  },
});
