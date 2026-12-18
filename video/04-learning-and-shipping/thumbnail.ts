import { AulaThumbnail, m } from "@beff/aula";

import { DIM, frames, pitchCurve, sample, teacher } from "./kit.ts";

/** The teacher's pitch curve in grey, and the student's curve of the same sentence on it. */
export default AulaThumbnail(() => {
  const kokoro = teacher();
  const student = sample("teacher-run1");
  const box = { left: -6, right: 6, bottom: -2.5, top: 2.5 };
  return m.VGroup(pitchCurve(kokoro.kokoro_hz, box, frames(kokoro), DIM, 8), pitchCurve(student.hz, box, frames(student)));
});
