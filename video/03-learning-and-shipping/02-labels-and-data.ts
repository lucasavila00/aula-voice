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
  tokenStrip,
  type Box,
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

export default defineChapter({
  heading: "Labels and data",
  metaphor: "two label ideas: pitch from the teacher, and duration windows that hold the right sound.",
  rows: () => {
    const pitchBox = plot(0.2, 1.8);
    const basePitch = baseline(pitchBox);
    const amber = pitchCurve(T.kokoro_hz, pitchBox, TOTAL, PITCH, 5);
    const pitchTitle = name("Kokoro pitch", 1.0, PITCH);
    const note = m.Text("earlier runs used a tracker · this release uses the teacher", { fontSize: 22, color: DIM }).moveTo([
      0, -0.4,
    ]);

    const ownSound = chip("own-sound durations", [0, 1.6], 4.4);
    const stripLate = tokenStrip(T.tokens, plot(-0.2, 0.4), TOTAL, { symbols: false });
    const stripLateName = name("Kokoro late", 0.1, LABEL, 22);
    const stripOwn = tokenStrip(T.tokens, plot(-1.7, -1.1), TOTAL, { symbols: false });
    const stripOwnName = name("own-sound", -1.4, PITCH, 22);
    const shiftArrow = m.Arrow([0, -0.35], [0, -0.95], { color: DIM, strokeWidth: 5, buff: 0.05 });

    return [
      paragraph`Early runs labelled pitch with a tracker on Kokoro's audio. This release uses Kokoro's own pitch curve, and voicing from the phonemes. The vowel rule is off. Tracker pathology and flag names live in the docs.`({
        sources: [
          "03-learning-and-shipping/notes.md",
          "../docs/model.md",
          "../docs/adr/001-run-6-narrator-head.md",
        ],
      }),
      say`Early runs labelled pitch with a tracker on Kokoro's audio.`,
      say`This release uses Kokoro's own pitch curve instead.`,
      show`Kokoro's amber pitch curve draws on a short plot. A dim note under it says earlier runs used a tracker; this release uses the teacher.``50%`((s) => {
        s.play(m.FadeIn(basePitch, pitchTitle), m.Create(amber), m.FadeIn(note));
      }),
      say`Voicing comes from the phonemes. The vowel rule stays off.`,

      paragraph`Kokoro's duration windows are one token late. Training uses own-sound labels so each token's window holds that token's sound. Aligners and millisecond medians live in the docs.`({
        sources: [
          "03-learning-and-shipping/notes.md",
          "../docs/model.md",
          "../docs/adr/001-run-6-narrator-head.md",
        ],
      }),
      say`Kokoro's duration windows are one token late.`,
      show`The pitch plot leaves. A chip named own-sound durations fades in. Below it, a late token strip appears.``50%`((s) => {
        s.play(m.FadeOut(basePitch, amber, pitchTitle, note));
        s.play(m.FadeIn(ownSound));
        s.play(m.FadeIn(stripLate, stripLateName));
      }),
      say`Training fixes that: each window holds that token's sound.`,
      show`A grey arrow grows down. A second strip named own-sound grows under it.``50%`((s) => {
        s.play(m.GrowArrow(shiftArrow));
        s.play(m.FadeIn(stripOwn, stripOwnName));
      }),
      say`That is the data idea. The file names are in the docs.`,
    ];
  },
});
