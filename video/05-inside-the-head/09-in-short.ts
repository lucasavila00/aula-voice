import { defineChapter, say, show } from "@beff/aula";

import { paragraph } from "./kit.ts";

const NOTES = "05-inside-the-head/notes.md";
const DATA = "05-inside-the-head/head.json";
const MODEL = "../src/aula_voice/model.py";

export default defineChapter({
  heading: "In short",
  metaphor: "three objects side by side, each playing its key motion once more: the frame strip with the channel column under it at the left, the phasor dial in the middle, and the windowed sample lines at the right",
  camera: "push-in",
  rows: () => {
    return [
      paragraph`["recap"] One frame enters as one hundred ninety-five numbers, the source of its pitch joins its channels, and eight blocks change the channels while the field grows to twenty-seven frames on each side.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`One frame enters as one hundred ninety-five numbers, and the source of its pitch joins its channels.`,
      show`The frame strip with the white outline of frame 66 across the top; below it at the left, the violet input column turns into a white column, and the amber source column slides onto it.``50%`,
      say`Eight blocks change the channels a little at a time, and the output sees twenty-seven frames on each side.`,
      show`The white band on the strip widens from frame 66 to frames 39 to 93.``60%`,

      paragraph`["recap"] For each bin below the edge, the trunk turns the source phasor and sets its length; the inverse STFT turns the bins into three hundred samples.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`For each bin, the trunk turns the source phasor and sets its length.`,
      show`In the middle, the dial of bin 15: the amber arrow, the pink arc and the blue arrow appear in turn (the real values of frame 66).``50%`,
      say`An inverse FFT, a Hann window and the overlap of two frames make three hundred samples of sound.`,
      show`At the right, two windowed green lines (frames 66 and 67) overlap by half and add into the green line of the real output samples.``60%`,
    ];
  },
});
