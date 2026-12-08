import { defineChapter, say, show } from "@beff/aula";

import { paragraph } from "./kit.ts";

const NOTES = "05-inside-the-head/notes.md";
const DATA = "05-inside-the-head/head.json";
const MODEL = "../src/aula_voice/model.py";
const TRACE = "../src/aula_voice/head_inside.py";

export default defineChapter({
  heading: "Eight blocks see wider",
  metaphor: "a white band on the time axis of the sentence that widens with each layer",
  camera: "drift",
  rows: () => {
    return [
      paragraph`The eight blocks repeat the same steps with their own weights, and each adds a change to the channels.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`The eight blocks repeat these steps, each with its own weights.`,
      show`A grey row of eight blocks along the top; under each block a white bar grows to the real ratio of its change to its input for frame 66.``100%`,
      say`In our frame, each block adds a change of about one fifth to two fifths of its input.`,

      paragraph`Each convolution of seven frames reaches three frames further on each side, and the nine convolutions of the head reach twenty-seven frames on each side.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`Each convolution of seven frames reaches three frames further on each side.`,
      show`The frame strip appears below the blocks, with the white outline of frame 66; a faint white band around it widens to three frames on each side.``40%`,
      say`The input layer and the eight blocks make nine of them, so one output frame sees twenty-seven frames on each side.`,
      show`The band widens in eight more steps of three frames, one step for each block, to frames 39 to 93.``100%`,
      say`That is about a third of a second each way.`,

      paragraph`The gradient of the frame's output measures the real pull of each input frame: zero outside the twenty-seven frames on each side, and largest near the frame.`({
        sources: [NOTES, DATA, TRACE],
      }),
      say`The gradient of the frame's output measures the real pull of each input frame.`,
      show`A white curve of the real pull of each input frame draws over the band, from frame 39 to frame 93.``100%`,
      say`It is zero outside these frames, and most of it comes from nine frames before to six frames after.`,
      show`The part of the curve above a tenth of its peak, frames 57 to 72, fills in white.``30%`,
    ];
  },
});
