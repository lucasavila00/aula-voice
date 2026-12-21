import { AulaChapter, m, say, show } from "@beff/aula";
import { paragraph } from "@beff/aula-method";

import { type Box, label, TOKEN } from "../shared/look.ts";
import { evenStrip, plain } from "../shared/speech.ts";
import { arc, COLUMN_ROW, columns, COUNT, slot, stateValues, STRESS, stressWeights, summed, TILE_ROW, tiles } from "./columns.ts";

const SENTENCE_ROW: Box = { left: -6.4, right: 6.4, bottom: -1.1, top: -0.4 };
const WHOLE = plain.tokens.length;
const LOW: Box = { ...COLUMN_ROW, bottom: -1.7, top: 0.3 };
const LOW_TILES: Box = { ...TILE_ROW, bottom: 0.5, top: 1.2 };

export default AulaChapter({
  id: "tokens-look-around",
  heading: say`Tokens look around`,
  metaphor: "arcs over the row of columns: each token takes something from the others.",
  camera: "drift",
  timeline: () => {
    const row = tiles(LOW_TILES);
    const before = columns(summed, LOW);
    const after = columns(stateValues, LOW);
    const links = m.VGroup(
      ...Array.from({ length: COUNT }, (_, i) => i).flatMap((i) =>
        Array.from({ length: COUNT }, (__, j) => j)
          .filter((j) => j > i)
          .map((j) => arc(slot(LOW, i, COUNT).x, slot(LOW, j, COUNT).x, 1.3, 0.3)),
      ),
    );
    const sentence = evenStrip(plain.tokens, SENTENCE_ROW);
    const at = (i: number) => slot(SENTENCE_ROW, i, WHOLE).x;
    const largest = Math.max(...stressWeights.filter((_, i) => i !== STRESS));
    const weights = m.VGroup(
      ...stressWeights.flatMap((w, i) => (i === STRESS ? [] : [arc(at(STRESS), at(i), -0.35, w / largest)])),
    );
    const from = label("stress mark of bread", TOKEN).moveTo([-2.4, -1.55]);
    const to = label("stress mark of on", "#FFFFFF").moveTo([3.2, -1.55]);
    const window = m
      .Rectangle({ width: slot(SENTENCE_ROW, 0, WHOLE).width * 7, height: 1.0, color: "#FFFFFF", strokeWidth: 4 })
      .moveTo([at(STRESS), -0.75]);
    return [
      paragraph`The text encoder lets each token take something from the other tokens.`({
        sources: ["../README.md", "../src/aula_voice/model.py", "the-body/body.json"],
      }),
      say`So far, each token knows only its own sound.`,
      show`the five tiles of "bread" stand over their columns, with nothing between them``30%`((s) => {
        s.play(m.FadeIn(row, before));
      }),
      say`The text encoder lets the tokens look at each other.`,
      show`arcs grow over the tiles, from each one to the others``60%`((s) => {
        s.play(m.LaggedStart(...links.split().map((l) => m.Create(l)), { lagRatio: 0.1 }));
      }),

      paragraph`Attention gives a token a weight for each other token of the sentence.`({
        sources: ["../src/aula_voice/model.py", "the-body/body.json"],
      }),
      say`It does this with attention, which gives one token a weight for each of the others.`,
      show`the picture opens to the whole sentence as 47 tiles, and arcs grow from one tile of "bread" to all of them``60%`((s) => {
        const mine = m.VGroup(...sentence.split().slice(22, 27));
        const rest = m.VGroup(...sentence.split().slice(0, 22), ...sentence.split().slice(27));
        s.play(m.FadeOut(links, before), m.ReplacementTransform(row, mine), m.FadeIn(rest));
        s.play(m.LaggedStart(...weights.split().map((w) => m.Create(w)), { lagRatio: 0.03 }));
      }),
      say`In this block, the stress mark of bread`,
      show`the tile where all the arcs start fills, and gets its name under it``60%`((s) => {
        const tile = sentence.split()[STRESS];
        if (!tile) throw new Error("the sentence has 47 tokens");
        s.play(tile.animate.setFill(TOKEN, { opacity: 0.9 }), m.FadeIn(from));
      }),
      say`looks hardest at the stress mark of the next word.`,
      show`the thickest arc turns white, and the tile at its end fills and gets its name``50%`((s) => {
        const strongest = weights.split()[27];
        const tile = sentence.split()[28];
        if (!strongest || !tile) throw new Error("the sentence has 47 tokens");
        s.play(
          strongest.animate.setStroke("#FFFFFF", { opacity: 1 }),
          tile.animate.setFill("#FFFFFF", { opacity: 0.8 }),
          m.FadeIn(to),
        );
      }),

      paragraph`A convolution then mixes each token with its near neighbours, and four blocks repeat both steps.`({
        sources: ["../README.md", "../src/aula_voice/model.py", "the-body/body.json"],
      }),
      say`Then a convolution mixes each token with its three neighbours on each side.`,
      show`the arcs leave, and a white window of seven tiles stands around the token and slides along the strip``80%`((s) => {
        s.play(m.FadeOut(weights, from, to), m.Create(window));
        s.play(window.animate.shift([2.5, 0]), { runTime: 2 });
      }),
      say`Four blocks repeat the two steps, and each token ends with a new list of numbers.`,
      show`the picture closes on "bread" again, and its five columns come back with other cells``50%`((s) => {
        s.play(m.FadeOut(sentence, window), m.FadeIn(m.VGroup(tiles(LOW_TILES), before)));
        s.play(m.ReplacementTransform(before, after));
      }),
    ];
  },
});
