import { AulaChapter, m, say, show } from "@beff/aula";
import { paragraph } from "@beff/aula-method";

import { type Box, label, PITCH, TEACHER } from "../shared/look.ts";
import { curve } from "../shared/speech.ts";

const ROW: Box = { left: -6.2, right: 6.2, bottom: -1.2, top: 2 };
const FRAMES = 60;
/** A diagram, not values of a model: the pitch falls from 1 to 0 in 4 frames, and the fall starts at `start`. */
const fall = (start: number) =>
  Array.from({ length: FRAMES }, (_, frame) => 1 - Math.min(1, Math.max(0, (frame - start) / 4)));
const STARTS = [14, 18, 22, 26, 30, 34, 38, 42];
const falls = STARTS.map(fall);
const average = Array.from(
  { length: FRAMES },
  (_, frame) => falls.reduce((sum, f) => sum + (f[frame] ?? 0), 0) / falls.length,
);
const line = (values: readonly number[], color: string, width: number) =>
  curve(values, ROW, { low: 0, high: 1, color, total: FRAMES, width });

export default AulaChapter({
  id: "fast-moves-are-averaged",
  heading: say`Fast moves are averaged`,
  metaphor: "eight steep falls at different times, and the one gentle slope that is their average.",
  camera: "drift",
  timeline: () => {
    const teacher = falls.map((f) => line(f, TEACHER, 4));
    const first = teacher[3];
    const mean = line(average, PITCH, 9);
    const teacherName = label("possible falls", TEACHER).moveTo([4.6, 1.5]);
    const meanName = label("average", PITCH, 36).moveTo([-4.6, 1.2]);
    return [
      paragraph`The teacher can make a fast fall at many times, and the text does not say when.`({
        sources: ["../docs/model.md"],
      }),
      say`One thing stays hard for the student, a fast move of the pitch.`,
      show`one teal line runs flat across the screen, then falls steeply``60%`((s) => {
        if (first) s.play(m.Create(first, { runTime: 1.8 }));
      }),
      say`The teacher may start such a fall a little earlier or a little later.`,
      show`more lines of the same shape come in, each with its fall at another time``50%`((s) => {
        s.play(
          m.LaggedStart(...teacher.filter((t) => t !== first).map((t) => m.FadeIn(t)), { lagRatio: 0.2 }),
          m.FadeIn(teacherName),
        );
      }),
      say`The text alone does not tell the student which one it will be.`,

      paragraph`The safest guess is the average of all the falls, and the average is slow.`({
        sources: ["../docs/model.md"],
      }),
      say`The guess with the smallest error is the average of them all.`,
      show`the teal lines go dim, and a thick amber line is drawn through them, with a long gentle slope``70%`((s) => {
        s.play(m.VGroup(...teacher).animate.setStroke(TEACHER, { opacity: 0.35 }));
        s.play(m.Create(mean, { runTime: 2 }), m.FadeIn(meanName));
      }),
      say`Every fall was fast, but their average is slow.`,
      show`one teal line lights up again, next to the amber slope``40%`((s) => {
        if (first) s.play(first.animate.setStroke(TEACHER, { width: 8, opacity: 1 }));
      }),
      say`So the fast moves of the student are a little softer than the moves of its teacher.`,
    ];
  },
});
