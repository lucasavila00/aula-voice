import { AulaChapter, m, say, show } from "@beff/aula";

import {
  DIM,
  FAINT,
  INK,
  LABEL,
  paragraph,
  PITCH,
  teacher,
  TOKEN,
  tokenStrip,
  VOICE,
  type Token,
} from "./kit.ts";

const T = teacher();
const NAME_X = -6.8;

const name = (text: string, y: number, color: m.Color = INK, fontSize = 26): m.Mobject =>
  m.Text(text, { fontSize, color }).moveTo([NAME_X, y], { alignedEdge: m.LEFT });

const chip = (text: string, center: m.Point, width: number, color: m.Color = DIM): m.Mobject => {
  const rect = m
    .Rectangle({ width, height: 0.7 })
    .setStroke(color, { width: 3, opacity: 1 })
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

export default AulaChapter({
  id: "labels-and-data",
  heading: say`Labels and data`,
  metaphor: "voicing from each token's sound class, and duration windows shifted onto each token's own sound.",
  camera: "off",
  timeline: () => {
    const voiceChip = chip("voicing from sound class", [0, 2.2], 5.4, VOICE);
    const voiceRules = m
      .Text("token class → frames · pause takes nearest sound · quiet stays off", {
        fontSize: 22,
        color: DIM,
      })
      .moveTo([0, 1.35]);

    const ownSound = chip("own-sound durations", [0, 2.15], 4.4, PITCH);
    const lateBox = { left: -5.0, right: 5.6, bottom: 0.2, top: 1.1 };
    const ownBox = { left: -5.0, right: 5.6, bottom: -1.7, top: -0.8 };
    const stripLate = tokenStrip(lateGot(GOT), lateBox, GOT_FRAMES, { symbols: true, fontSize: 36 });
    const stripOwn = tokenStrip(GOT, ownBox, GOT_FRAMES, { symbols: true, fontSize: 36 });
    for (const strip of [stripLate, stripOwn]) {
      const syms = strip.submobjects[1]?.submobjects ?? [];
      if (syms[0]) syms[0].scale(1.8);
      if (syms[4]) syms[4].scale(1.8);
    }
    const stripLateName = name("Kokoro raw", 0.65, LABEL, 22);
    const stripOwnName = name("own-sound", -1.25, PITCH, 22);
    const shiftArrow = m.Arrow([0, 0.05], [0, -0.55], { color: DIM, strokeWidth: 5, buff: 0.05 });
    const lateHint = m.Text("window holds the next token's sound", { fontSize: 20, color: TOKEN }).moveTo([0, -0.25]);
    const ownHint = m.Text("window holds this token's sound", { fontSize: 20, color: PITCH }).moveTo([0, -2.25]);
    const gotWord = m.Text("got", { fontSize: 26, color: DIM }).moveTo([0, 1.55]);

    return [
      paragraph`Voicing labels come from each token's sound class: vowel, voiced consonant, unvoiced consonant, or pause sets whether its frames are voiced. A pause takes the nearest sound; quiet frames stay unvoiced. Pitch values stay Kokoro's F0 on the frames that remain voiced.`({
        sources: ["04-learning-and-shipping/notes.md", "../docs/model.md", "../src/aula_voice/data/phonevoice.py"],
      }),
      say`Voicing labels come from each token's sound class.`,
      show`A teal chip named voicing from sound class fades in near the top.``40%`((s) => {
        s.play(m.FadeIn(voiceChip));
      }),
      say`The class of each token sets whether its frames are voiced: vowel, voiced consonant, unvoiced consonant, or pause. A pause takes the nearest sound, and quiet frames stay unvoiced.`,
      show`A dim line under the chip: token class to frames, pause takes nearest sound, quiet stays off.``20%`((s) => {
        s.play(m.FadeIn(voiceRules));
      }),

      paragraph`Kokoro's raw duration windows are one token late against its audio: the window of token i holds the sound of token i + 1.`({
        sources: ["04-learning-and-shipping/notes.md", "../docs/model.md", "../src/aula_voice/data/durfix.py"],
      }),
      say`Kokoro's raw duration windows are one token late against its audio. The window of a token holds the sound of the next token.`,
      show`The voicing chip leaves. A chip named own-sound durations fades in. Below it, the five boxes of got appear with late IPA: each box shows the next token's symbol. A label reads Kokoro raw.``75%`((s) => {
        s.play(m.FadeOut(voiceChip, voiceRules));
        s.play(m.FadeIn(ownSound, gotWord));
        s.play(m.FadeIn(stripLate, stripLateName, lateHint));
      }),

      paragraph`A student that learns those windows gets word times about forty-five milliseconds late and about seven tenths of a second of silence after the last sound. Training uses own-sound labels: each window is shifted onto that token's own sound.`({
        sources: ["04-learning-and-shipping/notes.md", "../docs/model.md", "../src/aula_voice/data/durfix.py"],
      }),
      say`A student that learns those windows gets word times about forty-five milliseconds late. It also gets about seven tenths of a second of silence after the last sound.`,
      say`Training uses own-sound labels, which shift each window onto the token's own sound.`,
      show`A grey arrow grows down. A second strip named own-sound grows under it with the true symbols — g, ɒ, t in their own boxes.``100%`((s) => {
        s.play(m.FadeOut(lateHint));
        s.play(m.GrowArrow(shiftArrow));
        s.play(m.FadeIn(stripOwn, stripOwnName, ownHint));
      }),
    ];
  },
});
