import { AulaVideo, say } from "@beff/aula";

export default AulaVideo({
  id: "how-speech-is-made",
  title: say`How Speech Is Made`,
  storyboard: `One sentence, "She keeps the fresh bread on the top shelf.", goes from letters to sound through the narrator model of aula. The central object is the strip: the tokens of the sentence as a row of tiles on a time axis. Every curve, length and wave is a real value of the released model (shared/curves.json).
- Blue tiles: tokens. Grey tiles: the blank token at each end. The width of a tile is its length in time.
- Amber line: pitch, on an axis in octaves. Purple bars: voiced frames. Green line: energy.
- White shape: the wave, the sound that comes out.
- Grey line behind a coloured line: the curve before an edit.`,
  music: false,
  thumbnail: () => import("./thumbnail.ts"),
  chapters: [
    () => import("./letters-to-sounds.ts"),
    () => import("./a-length-for-each-sound.ts"),
    () => import("./three-curves.ts"),
    () => import("./change-one-curve.ts"),
    () => import("./text-to-sound.ts"),



  ],
});
