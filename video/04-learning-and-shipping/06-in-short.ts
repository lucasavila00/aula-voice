import { AulaChapter, m, say, show } from "@beff/aula";

import {
  DIM,
  FAINT,
  frames,
  INK,
  LABEL,
  paragraph,
  PITCH,
  sample,
  tokenStrip,
  waveShape,
} from "./kit.ts";

const NAME_SIZE = 28;

const name = (text: string, x: number, y: number): m.Mobject =>
  m.Text(text, { fontSize: NAME_SIZE, color: INK }).moveTo([x, y]);

function greyBox(x: number, y: number, width: number, height: number, fill = 0.3): m.Mobject {
  return m
    .Rectangle({ width, height })
    .setStroke(DIM, { width: 3, opacity: 1 })
    .setFill(FAINT, { opacity: fill })
    .moveTo([x, y]);
}

function arrow(from: m.Point, to: m.Point): m.Mobject {
  return m.Arrow(from, to, { buff: 0.05, color: DIM, strokeWidth: 5, tipLength: 0.2 });
}

export default AulaChapter({
  id: "in-short",
  heading: say`In short`,
  metaphor: "one closing picture: a small deterministic student distilled from Kokoro.",
  camera: "off",
  timeline: () => {
    const plain = sample("main-plain");
    const total = frames(plain);
    const kokoro = greyBox(-4.8, 1.6, 2.4, 1.0);
    const kokoroTitle = name("Kokoro", -4.8, 1.6);
    const student = greyBox(0.2, 1.6, 2.8, 1.0);
    const studentTitle = name("student ~9M", 0.2, 1.6);
    const teachArrow = arrow([-3.5, 1.6], [-1.25, 1.6]);
    const fileChip = greyBox(4.6, 1.6, 2.8, 1.0, 0.25);
    const fileLabel = m.Text("34.1 MB", { fontSize: 28, color: PITCH }).moveTo([4.6, 1.6]);
    const shipArrow = arrow([1.65, 1.6], [3.15, 1.6]);

    const strip = tokenStrip(plain.tokens, { left: -5.5, right: -1.5, bottom: -0.1, top: 0.5 }, total, {
      symbols: false,
    });
    const wave = waveShape(plain.peak, { left: 0.5, right: 5.0, bottom: -0.5, top: 0.9 }, total);
    const sameArrow = arrow([-1.3, 0.2], [0.3, 0.2]);
    const sameNote = m.Text("same tokens → same wave", { fontSize: 28, color: DIM }).moveTo([0, -1.05]);
    const twangNote = m.Text("CPP 1.089: small twang", { fontSize: 28, color: LABEL }).moveTo([0, -1.65]);

    return [
      paragraph`The student is a small model distilled from Kokoro: it learns from the teacher's audio and labels, trains against that teacher, and ships as a thirty-four point one megabyte file.`({
        sources: ["04-learning-and-shipping/notes.md", "../docs/model.md", "recap"],
      }),
      say`The student is a small model distilled from Kokoro.`,
      show`Two grey boxes fade in: Kokoro on the left, student about nine million on the right, with an arrow between them. Texts on screen: 3.``40%`((s) => {
        s.play(m.FadeIn(kokoro, kokoroTitle, student, studentTitle));
        s.play(m.GrowArrow(teachArrow));
      }),
      say`It ships as a thirty-four point one megabyte file that aula runs in the browser.`,
      show`An arrow grows into a chip named thirty-four point one megabytes. Texts on screen: 4.``40%`((s) => {
        s.play(m.GrowArrow(shipArrow), m.FadeIn(fileChip, fileLabel));
      }),

      paragraph`The student always gives the same wave for the same tokens. A small twang remains on CPP.`({
        sources: ["04-learning-and-shipping/notes.md", "../docs/model.md", "recap"],
      }),
      say`The same tokens always give the same wave.`,
      show`Under the boxes, the token strip of main-plain slides in from the left. An arrow takes it into the green wave. A note: same tokens to same wave. Texts on screen: 5.``60%`((s) => {
        s.play(m.FadeIn(strip, { shift: [-1, 0] }));
        s.play(m.GrowArrow(sameArrow), m.GrowFromEdge(wave, m.LEFT), m.FadeIn(sameNote));
      }),
      say`A small twang remains, with a CPP of one point zero eight nine.`,
      show`A red note under it: CPP one point zero eight nine, small twang. Texts on screen: 6.``25%`((s) => {
        s.play(m.FadeIn(twangNote));
      }),
    ];
  },
});
