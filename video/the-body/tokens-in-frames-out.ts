import { AulaChapter, m, say, show } from "@beff/aula";
import { paragraph } from "@beff/aula-method";

import type { Box } from "../shared/look.ts";
import { columns, FRAME_COLOR, frameValues, lengths, owner, stateValues, TILE_ROW, tiles } from "./columns.ts";
import { LINE, soundBars, wordCurves } from "./word.ts";

const BIG: Box = { left: -5, right: 5, bottom: -1.5, top: 1.5 };

export default AulaChapter({
  id: "tokens-in-frames-out",
  heading: say`Tokens in, frames out`,
  metaphor: "the tiles, the thin columns and the white columns, one last time, from top to bottom.",
  camera: "breathe",
  timeline: () => {
    const row = tiles({ ...TILE_ROW, left: -5, right: 5 });
    const states = columns(stateValues, BIG);
    const frames = columns(
      owner.map((i) => stateValues[i] ?? []),
      BIG,
    );
    const done = columns(frameValues, BIG, FRAME_COLOR);
    const white = columns(frameValues, LINE, FRAME_COLOR);
    const sound = soundBars(BIG);
    return [
      paragraph`The head reads the white columns and the curves, and makes the sound.`({
        sources: ["../README.md", "../src/aula_voice/model.py", "shared/curves.json"],
      }),
      say`The body ends here, with one list of numbers for each frame.`,
      show`the twenty white columns of "bread" are on screen, large``30%`((s) => {
        s.play(m.FadeIn(done));
      }),
      say`The next part of the model, the head, turns this list and the three curves into sound.`,
      show`each white column closes into a bar, as tall as the wave of "bread" in that frame``60%`((s) => {
        s.play(...done.split().map((c, i) => m.ReplacementTransform(c, sound.split()[i] ?? c)));
      }),

      paragraph`Tokens learn from each other, get a length, become frames, and the frames get their curves.`({
        sources: ["recap"],
      }),
      say`Each token becomes a list of numbers, and it learns from the tokens around it.`,
      show`the wave leaves, and the five tiles of "bread" open into their blue columns again``60%`((s) => {
        s.play(m.FadeOut(sound), m.FadeIn(row));
        s.play(m.LaggedStart(...states.split().map((c) => m.GrowFromEdge(c, m.UP)), { lagRatio: 0.2 }));
      }),
      say`Its length turns it into frames.`,
      show`the five columns split into twenty thin ones``80%`((s) => {
        const groups = lengths.map((n, i) => {
          const start = lengths.slice(0, i).reduce((sum, k) => sum + k, 0);
          return m.VGroup(...frames.split().slice(start, start + n));
        });
        s.play(m.FadeOut(row), ...states.split().map((c, i) => m.ReplacementTransform(c, groups[i] ?? c)));
      }),
      say`The frames choose the pitch, the voicing and the energy of the voice.`,
      show`the thin columns turn white and move up, and the three curves are drawn under them``70%`((s) => {
        const { names, pitch, voicing, energy } = wordCurves();
        s.play(...frames.split().map((c, i) => m.ReplacementTransform(c, white.split()[i] ?? c)), m.FadeIn(names));
        s.play(m.Create(pitch), m.FadeIn(voicing), m.Create(energy));
      }),
    ];
  },
});
