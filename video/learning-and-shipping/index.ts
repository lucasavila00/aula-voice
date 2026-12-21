import { AulaVideo, say } from "@beff/aula";

export default AulaVideo({
  id: "learning-and-shipping",
  title: say`Learning from Kokoro`,
  storyboard: `A small model learns to speak from a large one, Kokoro, and becomes one file. The central object is a wave: the teacher's wave in teal above, the student's in white below. The waves, lengths and pitch are real values of "We walked along the river until it got dark." (shared/curves.json). The falls in "Fast moves are averaged" are a diagram: computed shapes, not values of a model.
- Teal: Kokoro, the teacher, and what it gives.
- White: the student, and its sound.
- Blue tiles: tokens and their lengths. Amber: pitch.
- Pink: the critics.`,
  music: false,
  thumbnail: () => import("./thumbnail.ts"),
  chapters: [
    () => import("./a-teacher-and-a-student.ts"),
    () => import("./what-the-teacher-gives.ts"),
    () => import("./practice.ts"),
    () => import("./fast-moves-are-averaged.ts"),
    () => import("./one-file.ts"),
  ],
});
