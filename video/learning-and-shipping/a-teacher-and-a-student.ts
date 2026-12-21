import { AulaChapter, embed, m, say, show } from "@beff/aula";
import { paragraph } from "@beff/aula-method";

import { label, TEACHER, WAVE } from "../shared/look.ts";
import kokoroClip from "../shared/samples/teacher-kokoro.wav";
import studentClip from "../shared/samples/teacher-student.wav";
import { LOW, studentWave, teacherWave, TOP } from "./pair.ts";

const SIDE = 3.4;
const square = (side: number, color: string) =>
  m.Square({ sideLength: side, color, strokeWidth: 4 }).setFill(color, { opacity: 0.25 });

export default AulaChapter({
  id: "a-teacher-and-a-student",
  heading: say`A teacher and a student`,
  metaphor: "a large teal square and a small white one, then the wave of each.",
  camera: "drift",
  timeline: () => {
    const big = square(SIDE, TEACHER).moveTo([-2.6, 0.5]);
    const small = square(SIDE * Math.sqrt(8.52 / 82), WAVE);
    small.moveTo([2.8, 0.5 - SIDE / 2 + small.height / 2]);
    const bigName = label("Kokoro", TEACHER, 36).moveTo([-2.6, 0.75]);
    const bigSize = label("82 million", TEACHER).moveTo([-2.6, 0.15]);
    const smallName = label("aula-voice", WAVE, 36).moveTo([2.8, 1.2]);
    const smallSize = label("8.5 million", WAVE).moveTo([2.8, 0.65]);
    const first = teacherWave(TOP);
    const second = studentWave(LOW);
    const firstName = label("Kokoro", TEACHER).moveTo([-5.6, 2.45]);
    const secondName = label("aula-voice", WAVE).moveTo([-5.4, 0.15]);
    return [
      paragraph`The narrator learned from another model, Kokoro, that is ten times larger.`({
        sources: ["../README.md", "https://huggingface.co/hexgrad/Kokoro-82M"],
      }),
      say`The narrator learned to speak from another model, and that teacher is Kokoro.`,
      show`a large teal square comes in with the name of the teacher``60%`((s) => {
        s.play(m.FadeIn(big, bigName));
      }),
      say`Kokoro has eighty-two million weights, the numbers that a model learns.`,
      show`the count of the weights comes in inside the square``40%`((s) => {
        s.play(m.FadeIn(bigSize));
      }),
      say`The student has eight and a half million, about ten times fewer.`,
      show`a white square with a tenth of the area comes in at the right, with its name and its count``40%`((s) => {
        s.play(m.FadeIn(small, { shift: m.LEFT }), m.FadeIn(smallName, smallSize));
      }),

      paragraph`Teacher and student say the same sentence.`({
        sources: ["../src/aula_voice/samples.py", "shared/curves.json"],
      }),
      say`This is a sentence from the teacher.`,
      show`the squares leave, and the teal wave of the sentence comes in at the top``30%`((s) => {
        s.play(m.FadeOut(big, bigName, bigSize, small, smallName, smallSize), m.FadeIn(first, firstName));
      }),
      embed`the clip of the teacher plays over its wave`(kokoroClip),
      say`This is the same sentence from the student.`,
      show`the white wave of the student comes in under the teal one``30%`((s) => {
        s.play(m.FadeIn(second, secondName));
      }),
      embed`the clip of the student plays over its wave`(studentClip),
      say`The student never heard a person, only the teacher.`,
    ];
  },
});
