import { defineChapter, say, show } from "@beff/aula";

import { paragraph } from "./kit.ts";

const NOTES = "05-inside-the-head/notes.md";
const DATA = "05-inside-the-head/head.json";
const MODEL = "../src/aula_voice/model.py";

export default defineChapter({
  heading: "One frame goes in",
  metaphor: "one column of numbers cut out of the sentence strip and fed into the machine from the left",
  camera: "push-in",
  rows: () => {
    return [
      paragraph`The head of the narrator model makes the wave of a sentence one frame at a time.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`This is the sentence "At about eight steps a second," spoken by the released narrator model.`,
      show`The frame strip draws from left to right across the upper half: violet token boxes at the bottom and the green outline of the real wave above them.``100%`,
      say`Its last part, the head, makes the wave one frame at a time.`,

      paragraph`The video follows one frame of twelve and a half milliseconds, in the vowel of "eight."`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`This video follows one frame in the vowel of "eight."`,
      show`A white outline marks frame 66 on the strip, in the vowel of "eight".``25%`,
      say`The frame is twelve and a half milliseconds long, and it ends as three hundred samples of sound.`,
      show`A thin green bracket under the marked frame spans its 300 samples of the wave.``30%`,

      paragraph`Each frame enters the head as one hundred ninety-five numbers: one hundred ninety-two from the body and the three curves of pitch, voicing and energy.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`The frame enters the head as a column of numbers.`,
      show`Out of the marked frame, a violet column of 192 ticks (the real body values of frame 66) drops to the lower left.``50%`,
      say`One hundred ninety-two of them come from the body, the part of the model before the head.`,
      say`Three more give the pitch, the voicing and the energy of the frame.`,
      show`Three short ticks join under the violet column: amber for pitch, teal for voicing, blue for energy (the real values of frame 66).``35%`,

      paragraph`The input layer is a convolution over time with a kernel of seven frames: each output frame mixes seven input frames into two hundred fifty-six channels.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`The first layer is a convolution over time, with a kernel of seven frames.`,
      show`Six more columns (the real inputs of frames 63 to 69) appear beside the first, three on each side, under a grey bracket.``40%`,
      say`Each of its outputs mixes the three frames before, the frame itself and the three frames after.`,
      show`Grey lines run from the seven columns into one point at the right.``50%`,
      say`Out come two hundred fifty-six channels for the frame.`,
      show`A white column of 256 ticks (the real output of the input layer for frame 66) grows from that point.``40%`,
    ];
  },
});
