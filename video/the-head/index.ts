import { AulaVideo, say } from "@beff/aula";

export default AulaVideo({
  id: "the-head",
  title: say`Inside the Head`,
  storyboard: `One frame of the vowel of "eight" goes through the head of the narrator model of aula, the part that writes the sound. The central object is a row of bins: a bar for each frequency. The bars start as an even source, the blocks reshape them, and they close into a wave. All values are real values of the released model for "At about eight steps a second." (the-head/head.json).
- White: the sound, its wave and its bins.
- Amber: the source at the pitch, and all that comes from it.
- Blue: the numbers inside the model. A brighter cell is a larger value.
- Pink: the noise part.
- Purple and green: voicing and energy.
- A bar shows the strength of a bin on a scale in decibels.`,
  music: false,
  thumbnail: () => import("./thumbnail.ts"),
  chapters: [
    () => import("./one-frame.ts"),
    () => import("./sound-as-bins.ts"),
    () => import("./a-source-at-the-pitch.ts"),
    () => import("./eight-blocks.ts"),
    () => import("./strength-and-angle.ts"),
    () => import("./the-noise-part.ts"),
    () => import("./back-to-a-wave.ts"),
  ],
});
