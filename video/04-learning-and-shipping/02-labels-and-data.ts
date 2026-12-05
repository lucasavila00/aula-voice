import { defineChapter, m, say, show } from "@beff/aula";

import {
  baseline,
  DIM,
  FAINT,
  frames,
  INK,
  LABEL,
  paragraph,
  PITCH,
  pitchCurve,
  teacher,
  TOKEN,
  tokenStrip,
  type Box,
  type Token,
} from "./kit.ts";

const T = teacher();
const TOTAL = frames(T);
const LEFT = -5.0;
const RIGHT = 5.6;
const NAME_X = -6.8;

const plot = (bottom: number, top: number): Box => ({ left: LEFT, right: RIGHT, bottom, top });
const name = (text: string, y: number, color: m.Color = INK, fontSize = 26): m.Mobject =>
  m.Text(text, { fontSize, color }).moveTo([NAME_X, y], { alignedEdge: m.LEFT });

const chip = (text: string, center: m.Point, width: number): m.Mobject => {
  const rect = m
    .Rectangle({ width, height: 0.7 })
    .setStroke(DIM, { width: 3, opacity: 1 })
    .setFill(FAINT, { opacity: 0.35 })
    .moveTo(center);
  const label = m.Text(text, { fontSize: 24, color: INK }).moveTo(center);
  return m.VGroup(rect, label);
};

/** Five tokens of "got" (+ spaces): frames 120–138. */
const GOT_START = 120;
const GOT_FRAMES = 18;
const FIRST = T.tokens.findIndex((t) => t.start === GOT_START);
const GOT = T.tokens.slice(FIRST, FIRST + 5).map((t) => ({ ...t, start: t.start - GOT_START }));

/** Late labels: each box shows the next token's symbol (Kokoro lag). */
function lateGot(tokens: readonly Token[]): Token[] {
  const out = tokens.map((t) => ({ ...t }));
  for (let i = 0; i < out.length - 1; i++) {
    out[i] = { ...out[i]!, symbol: tokens[i + 1]!.symbol };
  }
  out[out.length - 1] = { ...out[out.length - 1]!, symbol: "d" };
  return out;
}

export default defineChapter({
  heading: "Labels and data",
  metaphor: "two label ideas: pitch from the teacher, and duration windows that hold the right sound.",
  rows: () => {
    const pitchBox = plot(0.2, 1.8);
    const basePitch = baseline(pitchBox);
    const amber = pitchCurve(T.kokoro_hz, pitchBox, TOTAL, PITCH, 5);
    const pitchTitle = name("Kokoro pitch", 1.0, PITCH);
    const note = m.Text("pitch from the teacher · voicing from the phonemes", { fontSize: 22, color: DIM }).moveTo([
      0, -0.4,
    ]);

    const ownSound = chip("own-sound durations", [0, 2.15], 4.4);
    const lateBox = plot(0.2, 1.1);
    const ownBox = plot(-1.7, -0.8);
    const stripLate = tokenStrip(lateGot(GOT), lateBox, GOT_FRAMES, { symbols: true, fontSize: 36, minFrames: 1 });
    const stripOwn = tokenStrip(GOT, ownBox, GOT_FRAMES, { symbols: true, fontSize: 36, minFrames: 1 });
    // Enlarge pad dots so they read.
    for (const strip of [stripLate, stripOwn]) {
      const syms = strip.submobjects[1]?.submobjects ?? [];
      if (syms[0]) syms[0].scale(1.8);
      if (syms[4]) syms[4].scale(1.8);
    }
    const stripLateName = name("Kokoro late", 0.65, LABEL, 22);
    const stripOwnName = name("own-sound", -1.25, PITCH, 22);
    const shiftArrow = m.Arrow([0, 0.05], [0, -0.55], { color: DIM, strokeWidth: 5, buff: 0.05 });
    const lateHint = m.Text("each box holds the next token", { fontSize: 20, color: TOKEN }).moveTo([0, -0.25]);
    const ownHint = m.Text("each box holds its own sound", { fontSize: 20, color: PITCH }).moveTo([0, -2.25]);
    const gotWord = m.Text("got", { fontSize: 26, color: DIM }).moveTo([0, 1.55]);

    return [
      paragraph`Pitch labels come from Kokoro's own F0 curve. Voicing comes from the phonemes. Tracker names and flag inventories live in the docs.`({
        sources: ["04-learning-and-shipping/notes.md", "../docs/model.md"],
      }),
      say`Pitch labels come from Kokoro's own F0 curve — F0 is the fundamental frequency, how high the voice is.`,
      show`Kokoro's amber pitch curve draws on a short plot. A dim note under it: pitch from the teacher, voicing from the phonemes.``50%`((s) => {
        s.play(m.FadeIn(basePitch, pitchTitle), m.Create(amber), m.FadeIn(note));
      }),
      say`Voicing comes from the phonemes.`,

      paragraph`Kokoro's raw duration windows are one token late against its audio. This model trains on own-sound labels: each token's window holds that token's sound. Aligners and millisecond medians live in the docs.`({
        sources: ["04-learning-and-shipping/notes.md", "../docs/model.md"],
      }),
      say`Kokoro's raw duration windows are one token late against its audio.`,
      show`The pitch plot leaves. A chip named own-sound durations fades in. Below it, the five boxes of got appear with late IPA: each box shows the next token's symbol.``75%`((s) => {
        s.play(m.FadeOut(basePitch, amber, pitchTitle, note));
        s.play(m.FadeIn(ownSound, gotWord));
        s.play(m.FadeIn(stripLate, stripLateName, lateHint));
      }),
      say`This model trains on own-sound labels: each window holds that token's sound.`,
      show`A grey arrow grows down. A second strip named own-sound grows under it with the true symbols — g, ɒ, t in their own boxes.``100%`((s) => {
        s.play(m.FadeOut(lateHint));
        s.play(m.GrowArrow(shiftArrow));
        s.play(m.FadeIn(stripOwn, stripOwnName, ownHint));
      }),
      say`That is the data idea. The file names are in the docs.`,
    ];
  },
});
