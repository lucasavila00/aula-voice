import { AulaChapter, m, say, show } from "@beff/aula";
import { paragraph } from "@beff/aula-method";

import { type Box, DIM, label, TOKEN } from "../shared/look.ts";
import { strip } from "../shared/speech.ts";
import { columns, COUNT, FRAMES, lengths, owner, rawLengths, slot, stateValues, symbols, tiles } from "./columns.ts";

const TOP: Box = { left: -5.6, right: 5.6, bottom: 1.95, top: 2.65 };
const TALL: Box = { left: -5.6, right: 5.6, bottom: -0.3, top: 1.75 };
const PLACE: Box = { left: -5.6, right: 5.6, bottom: -1.7, top: -0.8 };

export default AulaChapter({
  id: "tokens-become-frames",
  heading: say`Tokens become frames`,
  metaphor: "five wide columns split into twenty thin ones, one for each frame of time.",
  camera: "breathe",
  timeline: () => {
    const row = tiles(TOP);
    const states = columns(stateValues, TALL);
    const raw = rawLengths.map((value, i) => label(value.toFixed(2), DIM, 40).moveTo([slot(TALL, i, COUNT).x, -0.9]));
    const whole = lengths.map((value, i) => label(String(value), TOKEN, 48).moveTo([slot(TALL, i, COUNT).x, -0.9]));
    const window = m
      .Rectangle({ width: 11.3, height: 2.2, color: "#FFFFFF", strokeWidth: 4 })
      .moveTo([0, (TALL.bottom + TALL.top) / 2]);
    let first = 0;
    const timed = strip(
      lengths.map((frames, i) => {
        const token = { symbol: symbols[i] ?? "", start: first, frames };
        first += frames;
        return token;
      }),
      TOP,
      FRAMES,
    );
    const marks = m.VGroup(
      ...timed.split().map((tile, i) => m.Text(symbols[i] ?? "", { fontSize: 48 }).moveTo(tile.getCenter())),
    );
    const copies = columns(
      owner.map((i) => stateValues[i] ?? []),
      TALL,
    );
    const place = m.VGroup(
      ...lengths.map((frames, i) => {
        const start = lengths.slice(0, i).reduce((sum, n) => sum + n, 0);
        const bars = Array.from({ length: frames }, (_, k) => {
          const { x, width } = slot(PLACE, start + k, FRAMES);
          const height = ((PLACE.top - PLACE.bottom) * (k + 0.5)) / frames;
          const bar = m.Rectangle({ width: width * 0.86, height, strokeWidth: 0, color: "#FFFFFF" });
          return bar.setFill("#FFFFFF", { opacity: 0.8 }).moveTo([x, PLACE.bottom + height / 2]);
        });
        return m.VGroup(...bars);
      }),
    );
    const brace = m.Brace(copies, m.DOWN, { color: DIM });
    const count = label("20 frames", TOKEN, 36).moveTo([0, -1.2]);
    return [
      paragraph`The duration predictor reads a token and its neighbours, and gives a length in frames.`({
        sources: ["../README.md", "../src/aula_voice/model.py", "the-body/body.json"],
      }),
      say`The duration predictor reads each token with its two neighbours on each side.`,
      show`the five columns of "bread" are on screen, and a white window closes around them, centred on the middle one``50%`((s) => {
        s.play(m.FadeIn(row, states));
        s.play(m.Create(window));
      }),
      say`It gives each token a length in frames, and a frame is twelve and a half milliseconds.`,
      show`the window leaves, and a number with two decimals drops out of each column``50%`((s) => {
        s.play(m.FadeOut(window), m.LaggedStart(...raw.map((r) => m.FadeIn(r, { shift: m.mul(m.DOWN, 0.4) })), { lagRatio: 0.2 }));
      }),
      say`The model rounds that length to a whole number.`,
      show`each number turns into a whole number: 4, 4, 3, 5 and 4``50%`((s) => {
        s.play(...raw.map((r, i) => m.FadeTransform(r, whole[i] ?? r)));
      }),

      paragraph`Expand copies the state of a token once for each of its frames.`({
        sources: ["../README.md", "../src/aula_voice/model.py", "the-body/body.json"],
      }),
      say`The next step, expand, copies each column as many times as its number says.`,
      show`each wide column splits into thin copies of itself, and the tile over it takes the same width``70%`((s) => {
        const groups = lengths.map((frames, i) => {
          const start = lengths.slice(0, i).reduce((sum, n) => sum + n, 0);
          return m.VGroup(...copies.split().slice(start, start + frames));
        });
        s.play(
          m.FadeOut(...whole),
          m.FadeOut(row),
          m.FadeIn(timed, marks),
          ...states.split().map((column, i) => m.ReplacementTransform(column, groups[i] ?? column)),
          { runTime: 2 },
        );
      }),
      say`Five tokens become twenty frames, a quarter of a second of sound.`,
      show`a bracket grows under the twenty thin columns, with their count``40%`((s) => {
        s.play(m.FadeIn(brace, count));
      }),

      paragraph`Each frame also gets its place inside its token.`({
        sources: ["../README.md", "../src/aula_voice/model.py"],
      }),
      say`The copies of one token are all the same, so the model tells them apart.`,
      say`It adds to each frame its place inside the token, from the start to the end.`,
      show`under each group of thin columns, small white bars rise like a stair from the first frame to the last``60%`((s) => {
        s.play(m.FadeOut(brace, count));
        s.play(m.LaggedStart(...place.split().map((stair) => m.GrowFromEdge(stair, m.DOWN)), { lagRatio: 0.3 }));
      }),
    ];
  },
});
