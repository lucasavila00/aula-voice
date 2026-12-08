import { defineChapter, say, show } from "@beff/aula";

import { paragraph } from "./kit.ts";

const NOTES = "05-inside-the-head/notes.md";
const DATA = "05-inside-the-head/head.json";
const MODEL = "../src/aula_voice/model.py";
const CONFIG = "../src/aula_voice/config.py";

export default defineChapter({
  heading: "One harmonic, two frames",
  metaphor: "two dials, one for each frame, where the arrows of one bin turn",
  camera: "off",
  rows: () => {
    return [
      paragraph`In a bin below the edge, the source gives a phasor: an arrow of length one at the phase of the source.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`Take bin fifteen, at six hundred hertz, the third harmonic of our frame.`,
      show`The bin axis with the blue curve of frame 66 runs along the top; a white mark on bin 15 drops a line to a dial at the lower left.``40%`,
      say`The source gives this bin a phasor, an arrow of length one at the phase of the source.`,
      show`An amber arrow of length one appears on the dial at the real angle 0.87 radians.``30%`,

      paragraph`The trunk turns the source phasor by its own angle, and the magnitude sets the length of the output arrow.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`The trunk turns this arrow by its own angle, minus one point six radians.`,
      show`A pink arc sweeps clockwise from the amber arrow by the real 1.58 radians.``50%`,
      say`The magnitude then sets its length, one point nine.`,
      show`A blue arrow grows along the end of the pink arc to the real length 1.92, at the angle minus 0.71 radians.``40%`,

      paragraph`From one frame to the next, the source phase turns fast with F0, and the trunk's angle changes little.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`In the next frame, the source arrow of this harmonic turns about seven and a half times.`,
      show`A second dial for frame 67 appears at the lower right; its amber arrow starts at 0.87 radians, spins seven full turns, and goes on to the real angle minus 2.59 (about seven and a half turns).``100%`,
      say`The trunk's angle moves by only a quarter of a radian.`,
      show`The pink arc of frame 67 (real, minus 1.84 radians) appears next to a faint copy of the arc of frame 66 (minus 1.58), and the blue arrow of frame 67 grows to its real length 2.42.``50%`,
      say`So the source carries the fast turn, and the trunk learns a small, smooth change.`,

      paragraph`From two thousand six hundred hertz up, the source phasor is fixed at angle zero, so the trunk's angle is the whole phase of the bin.`({
        sources: [NOTES, DATA, MODEL, CONFIG],
      }),
      say`The head drops the phase of the source in every bin from two thousand six hundred hertz up.`,
      show`The white mark moves to bin 80, at 3,200 Hz, to the right of the amber dashed line; on both dials the amber arrows go to angle zero.``40%`,
      say`There the phasor is always one, and the trunk's angle is the whole phase of the bin.`,
      show`Pink arcs and blue arrows appear on both dials at the real angles 1.65 and 1.53 radians, with the real lengths 0.58 and 2.16.``50%`,
    ];
  },
});
