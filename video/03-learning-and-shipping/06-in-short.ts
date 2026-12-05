import { defineChapter, m, say, show } from "@beff/aula";

import {
  DIM,
  FAINT,
  frames,
  INK,
  LABEL,
  paragraph,
  PITCH,
  pitchCurve,
  sample,
  teacher,
  tokenStrip,
  waveShape,
  type Box,
} from "./kit.ts";

const NAME_SIZE = 26;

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

export default defineChapter({
  heading: "In short",
  metaphor: "the chain of this video in one row: teacher, labels, training, metrics, then a small model that ships the same wave each time.",
  rows: () => {
    const T = teacher();
    const plain = sample("main-plain");
    const total = frames(plain);
    const kokoro = greyBox(-5.2, 1.8, 2.2, 0.9);
    const kokoroTitle = name("Kokoro", -5.2, 1.8);
    const student = greyBox(-1.8, 1.8, 2.0, 0.9);
    const studentTitle = name("run 6", -1.8, 1.8);
    const teachArrow = arrow([-4.1, 1.8], [-2.8, 1.8]);

    const pitchBox: Box = { left: 0.2, right: 5.8, bottom: 1.2, top: 2.4 };
    const amber = pitchCurve(T.kokoro_hz, pitchBox, frames(T), PITCH, 4);
    const pitchLabel = m.Text("labels", { fontSize: 24, color: PITCH }).moveTo([3.0, 2.65]);

    const trainChip = greyBox(-5.0, -0.2, 3.2, 1.0);
    const trainLabel = name("training", -5.0, -0.2);
    const metricChip = greyBox(-0.8, -0.2, 3.2, 1.0);
    const metricLabel = name("metrics", -0.8, -0.2);
    const cppMark = m.Text("CPP 1.089", { fontSize: 22, color: LABEL }).moveTo([-0.8, -0.85]);

    const model = greyBox(4.2, -0.2, 2.0, 1.4);
    const modelLabel = name("9.0M", 4.2, -0.2);
    const shipArrow = arrow([0.9, -0.2], [3.2, -0.2]);
    const fileChip = greyBox(4.2, -2.0, 3.6, 0.8);
    const fileLabel = m.Text("21.2 MB · aula", { fontSize: 24, color: PITCH }).moveTo([4.2, -2.0]);

    const strip = tokenStrip(plain.tokens, { left: -6.2, right: -2.6, bottom: -2.3, top: -1.8 }, total, {
      symbols: false,
    });
    const wave = waveShape(plain.peak, { left: -1.8, right: 1.8, bottom: -2.55, top: -1.55 }, total);
    const sameArrow = arrow([-2.5, -2.05], [-1.9, -2.05]);
    const sameNote = m.Text("same tokens → same wave", { fontSize: 24, color: DIM }).moveTo([0, -3.1]);

    return [
      paragraph`The student of this video, run 6 at fifty thousand steps, learns from Kokoro's audio and from pitch and duration labels that no longer use a tracker.`({
        sources: [
          "03-learning-and-shipping/notes.md",
          "../docs/arch/run-6-arm-23.md",
          "../docs/model.md",
        ],
      }),
      say`Here is the video in short. The student learns from Kokoro.`,
      show`Two grey boxes fade in near the top: Kokoro on the left and run 6 on the right, with a grey arrow from teacher to student. Texts on screen: 3.``40%`((s) => {
        s.play(m.FadeIn(kokoro, kokoroTitle, student, studentTitle));
        s.play(m.GrowArrow(teachArrow));
      }),
      say`Its labels are Kokoro's own pitch curve, with phoneme voicing, and own-sound durations.`,
      show`To the right of the student box, Kokoro's amber pitch curve draws in a short plot named labels. Texts on screen: 4.``50%`((s) => {
        s.play(m.Create(amber), m.FadeIn(pitchLabel));
      }),

      paragraph`It trains with the arm 23 recipe to fifty thousand steps; CPP sits a little above Kokoro's, so a small twang remains open; the shipped file that aula uses is about twenty-one point two megabytes.`({
        sources: [
          "03-learning-and-shipping/notes.md",
          "../docs/arch/run-6-arm-23.md",
          "../docs/adr/001-run-6-narrator-head.md",
        ],
      }),
      say`Training follows the arm twenty-three recipe.`,
      show`A chip named training fades in on the left under the teacher row. Texts on screen: 5.``40%`((s) => {
        s.play(m.FadeIn(trainChip, trainLabel));
      }),
      say`The metrics include CPP, a little above Kokoro's.`,
      show`A chip named metrics fades in beside it, with CPP 1.089 under it. Texts on screen: 6.``40%`((s) => {
        s.play(m.FadeIn(metricChip, metricLabel, cppMark));
      }),
      say`The model is about nine million parameters. aula ships the twenty-one point two megabyte file.`,
      show`An arrow grows from the metrics chip into a box named 9.0M. Under that box, a chip named 21.2 MB aula fades in. Texts on screen: 8.``50%`((s) => {
        s.play(m.GrowArrow(shipArrow), m.FadeIn(model, modelLabel));
        s.play(m.FadeIn(fileChip, fileLabel));
      }),

      paragraph`The recap ends on the same tokens giving the same wave.`({
        sources: ["recap"],
      }),
      say`The same tokens give the same wave.`,
      show`At the bottom, the token strip of main-plain slides in from the left. An arrow takes it into the green wave of the same sample. A short note under them says same tokens to same wave. The teacher row and the metric chips stay. Texts on screen: 8.``50%`((s) => {
        s.play(m.FadeIn(strip, { shift: [-1, 0] }));
        s.play(m.GrowArrow(sameArrow), m.GrowFromEdge(wave, m.LEFT), m.FadeIn(sameNote));
      }),
    ];
  },
});
