import { AulaChapter, m, say, show } from "@beff/aula";
import { paragraph } from "@beff/aula-method";

import { type Box, label, midY, PITCH, TEACHER, TOKEN, WAVE } from "../shared/look.ts";
import { kokoro, pitchCurve, wave, waveBars, xAt } from "../shared/speech.ts";
import { SHOWN } from "./pair.ts";

const SOUND: Box = { left: -6.2, right: 6.2, bottom: 0.9, top: 2.3 };
const PITCH_ROW: Box = { left: -6.2, right: 6.2, bottom: -1.6, top: 0.2 };
/** The frames of the word "walked", with the gap before it. */
const [FROM, TO] = [12, 34];
const WORD_SOUND: Box = { left: -5.5, right: 5.5, bottom: 0.4, top: 2.4 };
const TILES: Box = { left: -5.5, right: 5.5, bottom: -0.9, top: 0 };
const at = (frame: number) => xAt(TILES, frame - FROM, TO - FROM);

export default AulaChapter({
  id: "what-the-teacher-gives",
  heading: say`What the teacher gives`,
  metaphor: "a wave with its pitch line, then a row of letters that slides one place to the left to sit under its own sound.",
  camera: "push-in",
  timeline: () => {
    const hours = m.VGroup(
      ...Array.from({ length: 26 }, (_, i) =>
        m
          .Square({ sideLength: 0.72, color: TEACHER, strokeWidth: 3 })
          .setFill(TEACHER, { opacity: 0.3 })
          .moveTo([((i % 13) - 6) * 0.9, 1.3 - Math.floor(i / 13) * 0.9]),
      ),
    );
    const count = label("26 hours", TEACHER, 40).moveTo([0, -0.8]);
    const sound = wave(kokoro.peak, SOUND, TEACHER, SHOWN);
    const pitch = pitchCurve(kokoro.kokoro_hz, PITCH_ROW, { low: 110, high: 250, total: SHOWN });
    const windows = kokoro.tokens.filter((t) => t.start >= FROM && t.start + t.frames <= TO);
    const word = waveBars(kokoro.peak.slice(FROM, TO), WORD_SOUND, TEACHER);
    const tiles = m.VGroup(
      ...windows.map((t) => {
        const rect = m.Rectangle({
          width: at(t.start + t.frames) - at(t.start) - 0.05,
          height: TILES.top - TILES.bottom,
          color: TOKEN,
          strokeWidth: 3,
        });
        return rect.setFill(TOKEN, { opacity: 0.2 }).moveTo([(at(t.start) + at(t.start + t.frames)) / 2, midY(TILES)]);
      }),
    );
    const letters = windows.map((t, i) => {
      const tile = tiles.split()[i];
      return m.Text(t.symbol?.trim() || "·", { fontSize: 44 }).moveTo(tile ? tile.getCenter() : [0, 0]);
    });
    /** The sound of the k: the closed mouth before the t, frames 24 to 28. */
    const quiet = m
      .Rectangle({ width: at(28) - at(24), height: 1.1, color: WAVE, strokeWidth: 4 })
      .moveTo([at(26), midY(WORD_SOUND)]);
    return [
      paragraph`The training set is 26 hours of speech, all of it from Kokoro.`({
        sources: ["../README.md", "https://github.com/lucasavila00/aula-voice/releases/tag/v0.2.13"],
      }),
      say`Kokoro read thousands of short texts, twenty-six hours of speech.`,
      show`twenty-six teal squares, one for each hour, fill two rows``50%`((s) => {
        s.play(m.LaggedStart(...hours.split().map((h) => m.FadeIn(h, { scale: 0.6 })), { lagRatio: 0.1 }));
        s.play(m.FadeIn(count));
      }),
      say`Each clip is a lesson, and it comes with the values inside the teacher.`,
      show`the squares close into the teal wave of one sentence``50%`((s) => {
        s.play(m.FadeOut(count), m.ReplacementTransform(hours, sound));
      }),
      say`One of them is the pitch that Kokoro chose for each frame.`,
      show`the amber pitch line is drawn under the wave``50%`((s) => {
        s.play(m.Create(pitch, { runTime: 2 }));
      }),

      paragraph`Kokoro also gives a length for each token, but each length is one token late.`({
        sources: ["../docs/model.md", "../src/aula_voice/data/durfix.py", "shared/curves.json"],
      }),
      say`Another is the length of each token.`,
      show`the picture closes on the word "walked": its wave, and under it a row of tiles with one letter each``40%`((s) => {
        s.play(m.FadeOut(pitch), m.FadeOut(sound), m.FadeIn(word));
        s.play(m.FadeIn(tiles, ...letters));
      }),
      say`But Kokoro gives these lengths one token late, each tile stands under the sound of the next letter.`,
      show`the quiet part of the wave, the sound of the k, gets a white frame, and the tile under it has another letter``25%`((s) => {
        s.play(m.Create(quiet));
      }),
      say`So before the training, every letter moves back by one tile.`,
      show`all the letters slide one tile to the left, and the k arrives under its quiet part of the wave``35%`((s) => {
        const [first, ...rest] = letters;
        if (!first) throw new Error("the word has letters");
        const next = m.Text("·", { fontSize: 44 }).moveTo(tiles.split().at(-1)?.getCenter() ?? [0, 0]);
        s.play(
          m.FadeIn(next, { shift: m.LEFT }),
          m.FadeOut(first, { shift: m.LEFT }),
          ...rest.map((letter, i) => letter.animate.moveTo(tiles.split()[i]?.getCenter() ?? [0, 0])),
          { runTime: 2 },
        );
      }),

      paragraph`With the moved lengths, the start of a word is right to a few milliseconds.`({
        sources: ["../docs/model.md"],
      }),
      say`Without this step, each word of the student came about forty-five milliseconds late.`,
      show`a bracket under the row marks a step as wide as forty-five milliseconds``50%`((s) => {
        const width = (45 / 12.5) * (at(1) - at(0));
        const line = m.Line([at(16), -1.2], [at(16) + width, -1.2], { color: PITCH, strokeWidth: 6 });
        const size = label("45 ms", PITCH).moveTo([at(16) + width / 2, -1.6]);
        s.play(m.Create(line), m.FadeIn(size));
      }),
      say`Now the times of the words are right, and a video can move on the exact word.`,
    ];
  },
});
