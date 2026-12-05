import { defineChapter, m, say, show } from "@beff/aula";

import { arrow, chip, DIM, INK, label, paragraph, TOKEN } from "./kit.ts";

const NOTES = "02-the-body/notes.md";
const CODE = "../src/aula_voice/model.py";
const MODEL = "../docs/model.md";
const V1 = "01-how-speech-is-made/notes.md";

export default defineChapter({
  heading: "Tokens to frames",
  metaphor: "a strip of token boxes stretches into a longer strip of frames — Expand copies each token across its length.",
  rows: () => {
    let strip: m.Mobject;
    let frames: m.Mobject;

    return [
      paragraph`Video one left a chain: tokens, lengths, Expand, three curves, then a head. This video opens the body — everything before the head — so the next video can open the head itself.`({
        sources: [NOTES, V1, CODE],
      }),
      say`Video one left a chain: tokens, lengths, Expand, three curves, then a head.`,
      show`Five chips in a row fade in faintly: tokens, lengths, Expand, curves, head. The first four brighten; the head stays dim.``50%`((s) => {
        const names = ["tokens", "lengths", "Expand", "curves", "head"];
        const chips = names.map((n, i) => {
          const x = -5.2 + i * 2.55;
          const c = i === 4 ? DIM : INK;
          return chip(n, i < 4 ? "body" : "next video", x, 1.5, c);
        });
        strip = m.VGroup(...chips);
        s.play(m.FadeIn(...chips));
      }),
      say`This video opens the body: everything before the head.`,

      paragraph`The model embeds each token with a voice into one hundred ninety-two numbers, then a text encoder mixes those tokens. The duration predictor gives each token a length in frames. A frame is twelve and a half milliseconds — eighty make a second — the same frame as video one.`({
        sources: [NOTES, CODE, MODEL, V1],
      }),
      say`The model embeds each token with a voice into one hundred ninety-two numbers, then a text encoder mixes those tokens.`,
      show`The five chips leave. A violet chip labelled text encoder fades in: 192 per token.``40%`((s) => {
        s.play(m.FadeOut(strip));
        strip = chip("text encoder", "192 per token + voice", -3.5, 0.8, TOKEN);
        s.play(m.FadeIn(strip));
      }),
      say`The duration predictor gives each token a length in frames.`,
      show`An arrow into a chip: durations · whole frames.``40%`((s) => {
        const a = arrow([-1.85, 0.8], [-0.3, 0.8], DIM, 2);
        const d = chip("durations", "frames per token", 1.5, 0.8, DIM);
        s.play(m.GrowArrow(a), m.FadeIn(d));
        strip = m.VGroup(strip, a, d);
      }),
      say`A frame is twelve and a half milliseconds. Eighty frames make a second.`,

      paragraph`Expand builds the frame timeline from those lengths. For each token it copies that token's encoder state into as many frames as the length. So each frame carries the sound it belongs to, not a blank slot.`({
        sources: [NOTES, CODE, MODEL, V1],
      }),
      say`Expand builds the frame timeline from those lengths.`,
      show`Under the chips, a short violet strip of three equal boxes grows into a longer strip of many thin frames. The name Expand appears.``75%`((s) => {
        const before = m.VGroup(
          ...[0, 1, 2].map((i) =>
            m
              .Rectangle({ width: 1.1, height: 0.55 })
              .setStroke(TOKEN, { width: 2, opacity: 1 })
              .setFill(TOKEN, { opacity: 0.25 })
              .moveTo([-3.5 + i * 1.3, -1.4]),
          ),
        );
        const after = m.VGroup(
          ...Array.from({ length: 12 }, (_, i) =>
            m
              .Rectangle({ width: 0.55, height: 0.55 })
              .setStroke(TOKEN, { width: 1.5, opacity: 1 })
              .setFill(TOKEN, { opacity: 0.35 })
              .moveTo([-4.0 + i * 0.7, -1.4]),
          ),
        );
        const name = label("Expand: copy each token across its frames", INK, 18).moveTo([0, -2.2]);
        frames = m.VGroup(before, name);
        s.play(m.FadeIn(before, name));
        s.play(m.Transform(before, after));
        frames = m.VGroup(before, name);
      }),
      say`For each token it copies that token's encoder state into as many frames as the length.`,
      say`So each frame carries the sound it belongs to.`,
    ];
  },
});
