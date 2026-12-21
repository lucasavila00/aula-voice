import { AulaVideo, say } from "@beff/aula";

export default AulaVideo({
  id: "the-body",
  title: say`Inside the Body`,
  storyboard: `The five tokens of the word "bread" go through the body of the narrator model of aula, the part before the sound. The central object is a row of columns: each column is the list of numbers of one token, then of one frame. The values are the real values of the released model for "She keeps the fresh bread on the top shelf." (the-body/body.json).
- Blue tile: a token. Blue column: a list of 192 numbers. A brighter cell is a larger value. The three dots under a column say that the list goes on.
- White column: the state of a frame after the last stack, which is what the body gives.
- Blue arc: what one column takes from another. A thicker arc is a larger weight.
- Amber line: pitch. Purple bar: voicing. Green line: energy.`,
  music: false,
  thumbnail: () => import("./thumbnail.ts"),
  chapters: [
    () => import("./a-token-becomes-numbers.ts"),
    () => import("./tokens-look-around.ts"),
    () => import("./tokens-become-frames.ts"),
    () => import("./frames-get-their-curves.ts"),
    () => import("./tokens-in-frames-out.ts"),
  ],
});
