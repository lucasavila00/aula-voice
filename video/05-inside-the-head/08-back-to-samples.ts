import { defineChapter, say, show } from "@beff/aula";

import { paragraph } from "./kit.ts";

const NOTES = "05-inside-the-head/notes.md";
const DATA = "05-inside-the-head/head.json";
const MODEL = "../src/aula_voice/model.py";
const CONFIG = "../src/aula_voice/config.py";

export default defineChapter({
  heading: "Bins back to samples",
  metaphor: "window-shaped tiles of samples that overlap by half and add into one strip of wave",
  camera: "off",
  rows: () => {
    return [
      paragraph`An inverse FFT turns the three hundred and one complex bins of the frame into six hundred samples.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`The harmonic part and the aperiodic part add into three hundred and one complex bins for the frame.`,
      show`A row of 301 thin blue bars (the real magnitude of each bin of frame 66) stands over the bin axis at the top.``40%`,
      say`An inverse FFT turns them into six hundred samples.`,
      show`The bars fold down into a green line of the real 600 samples of frame 66, in the middle row.``60%`,

      paragraph`A Hann window fades each frame to zero at both ends, and with a hop of three hundred, each sample of sound is the sum of two windowed frames.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`A Hann window then fades the samples to zero at both ends.`,
      show`A grey Hann hump appears over the green line, and the line takes its shape (the real samples times the window).``50%`,
      say`The frames before and after do the same, three hundred samples apart, so each sample of sound is the sum of two windowed frames.`,
      show`The windowed green lines of frames 65 and 67 (real) slide in, one row above and one row below, each shifted by half a window; grey lines join the overlapping halves.``100%`,

      paragraph`The head divides the sum by the sum of the squared windows, and keeps the three hundred samples of the frame.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`The sum of the squared windows swings between one half and one along the frame.`,
      show`A grey curve of the real sum of the squared windows (0.5 to 1.0) draws under the middle half of frame 66.``40%`,
      say`The head divides by it, and keeps the three hundred samples of the frame.`,
      show`A green line of the real 300 output samples of frame 66 appears at the bottom, under the middle half of the window.``50%`,

      paragraph`A window of six hundred samples holds the burst of a stop apart from the next vowel; a window of twelve hundred would hold both.`({
        sources: [NOTES, DATA, CONFIG],
      }),
      say`The window of six hundred samples spans twenty-five milliseconds.`,
      show`The rows leave; a green line of the real wave around the t of "steps", frames 80 to 94, fills the middle, and a grey Hann hump sits on frame 86, the burst.``40%`,
      say`The burst of the t in "steps" gets a window of its own, and the vowel starts in a later one.`,
      show`A second grey hump appears on frame 88, where the vowel starts.``30%`,
      say`A window of twelve hundred samples would hold the burst and the vowel together.`,
      show`A dashed grey hump twice as wide (1,200 samples, 50 ms), centred on frame 87, covers both the burst and the start of the vowel.``40%`,
    ];
  },
});
