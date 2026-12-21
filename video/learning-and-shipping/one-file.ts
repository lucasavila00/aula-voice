import { AulaChapter, m, say, show } from "@beff/aula";
import { paragraph } from "@beff/aula-method";

import { type Box, DIM, label, TOKEN } from "../shared/look.ts";
import { studentWave, teacherWave } from "./pair.ts";

const PER_MB = 9 / 34.1;
const BAR: Box = { left: -4.5, right: 4.5, bottom: 1.1, top: 2 };
const bar = (megabytes: number, y: number, color: string) => {
  const width = megabytes * PER_MB;
  const rect = m.Rectangle({ width, height: 0.9, color, strokeWidth: 3 }).setFill(color, { opacity: 0.3 });
  return rect.moveTo([BAR.left + width / 2, y]);
};
const RESULT: Box = { left: -6.2, right: 6.2, bottom: -1.2, top: 1.6 };

export default AulaChapter({
  id: "one-file",
  heading: say`One file`,
  metaphor: "a long bar that shrinks, then drops into the window of a browser.",
  camera: "push-in",
  timeline: () => {
    const exact = bar(34.1, 1.55, DIM);
    const exactName = label("34 MB", "#FFFFFF", 34).moveTo([0, 1.55]);
    const rounded = bar(20.3, -0.1, TOKEN);
    const roundedName = label("20 MB", "#FFFFFF", 34).moveTo(rounded.getCenter());
    const frame = m.RoundedRectangle({ width: 7.4, height: 3.6, cornerRadius: 0.2, color: DIM, strokeWidth: 4 }).moveTo([0, 0.3]);
    const rule = m.Line([-3.7, 1.5], [3.7, 1.5], { color: DIM, strokeWidth: 3 });
    const buttons = m.VGroup(...[0, 1, 2].map((i) => m.Dot([-3.35 + i * 0.35, 1.8], { radius: 0.09, color: DIM })));
    const inside: Box = { left: -3.2, right: 3.2, bottom: -1.1, top: 1 };
    const spoken = studentWave(inside);
    const teacher = teacherWave(RESULT);
    const student = studentWave(RESULT);
    return [
      paragraph`The trained model is one file, and rounding makes it 20 MB.`({
        sources: ["../README.md", "../docs/tools.md", "../src/aula_voice/avw2.py"],
      }),
      say`After the training, all that the student knows is in its weights, a file of thirty-four megabytes.`,
      show`a long grey bar grows from the left, with its size``30%`((s) => {
        s.play(m.GrowFromEdge(exact, m.LEFT), m.FadeIn(exactName));
      }),
      say`To make it smaller, the weights are rounded, and twenty megabytes remain.`,
      show`a copy of the bar drops down, gets shorter and turns blue, with its new size``50%`((s) => {
        s.play(m.ReplacementTransform(exact.copy(), rounded), { runTime: 1.5 });
        s.play(m.FadeIn(roundedName));
      }),

      paragraph`The model runs in the browser, and the same text always gives the same sound.`({
        sources: ["../README.md"],
      }),
      say`That is small enough for a web page, so the model runs in the browser of the viewer.`,
      show`the bars leave, the window of a browser is drawn, and the blue bar drops into it``50%`((s) => {
        s.play(m.FadeOut(exact, exactName, roundedName), m.Create(frame), m.FadeIn(rule, buttons));
        s.play(rounded.animate.scale(0.5).moveTo([0, 0]));
      }),
      say`Nothing in it is random, so the same text always gives the same sound.`,
      show`the bar in the window opens into the white wave of the sentence``50%`((s) => {
        s.play(m.ReplacementTransform(rounded, spoken));
      }),

      paragraph`A large teacher gave the lessons, and a small student learned to say them.`({
        sources: ["recap"],
      }),
      say`Kokoro gave twenty-six hours of lessons, with the pitch and the length of every sound.`,
      show`the window leaves, and the teal wave of the teacher fills the screen``50%`((s) => {
        s.play(m.FadeOut(frame, rule, buttons, spoken), m.FadeIn(teacher));
      }),
      say`The student compared, corrected and tried again, until it spoke in the voice of its teacher.`,
      show`the teal wave changes into the white wave of the student``60%`((s) => {
        s.play(m.ReplacementTransform(teacher, student), { runTime: 1.8 });
      }),
      say`Now one small file can read any text aloud.`,
    ];
  },
});
