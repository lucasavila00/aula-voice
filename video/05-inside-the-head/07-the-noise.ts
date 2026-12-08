import { defineChapter, embed, say, show } from "@beff/aula";

import { paragraph } from "./kit.ts";

const NOTES = "05-inside-the-head/notes.md";
const DATA = "05-inside-the-head/head.json";
const MODEL = "../src/aula_voice/model.py";
const TRACE = "../src/aula_voice/head_inside.py";

export default defineChapter({
  heading: "The aperiodic part",
  metaphor: "a ribbon of noise samples, cut by the frame's window and laid over the frequency axis",
  camera: "drift",
  rows: () => {
    return [
      paragraph`The aperiodic part starts from a noise in time that is a fixed function of the sample index.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`The aperiodic part starts from a noise in time.`,
      show`A coral line of the real 600 noise samples in the window of frame 66 draws across the upper middle.``100%`,
      say`Each sample comes from a hash of its own index, hash32, so every run gives the same noise.`,

      paragraph`The STFT of the noise, scaled to a mean power of one in each bin, is multiplied by the exponential of the aperiodic number and added to the harmonic part.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`An STFT with the frame's window turns the noise into bins, each with a mean power of one.`,
      show`The coral noise line folds down into a coral curve of the real noise magnitude of each bin over the bin axis.``60%`,
      say`The head scales each bin by the exponential of its aperiodic number, and adds it to the harmonic part.`,
      show`The coral curve sinks to the real aperiodic magnitudes of frame 66, close to the axis, and a blue curve of the real harmonic magnitudes appears above it.``50%`,

      paragraph`In this release the aperiodic part stays small over the whole sentence, and the high bins of the s get their level from the harmonic part.`({
        sources: [NOTES, DATA, TRACE],
      }),
      say`The aperiodic part of the wave peaks at about two hundredths, and the whole wave at about seven tenths.`,
      show`The frame strip appears at the bottom with two outlines: the green outline of the whole wave, and the coral outline of the aperiodic part, almost flat.``60%`,
      say`In the s of "steps," the harmonic part gives the level of the bins above six thousand hertz.`,
      show`A white outline marks frame 82 on the strip; on the bin axis the curves change to frame 82: a tall blue curve on the right of the amber lines, and the coral curve flat near zero.``60%`,

      paragraph`The clips of the sentence play in turn: the whole wave, the harmonic part alone and the aperiodic part alone.`({
        sources: [NOTES, TRACE],
      }),
      say`Here is the whole wave of the head.`,
      show`The white outline on the strip widens to cover the whole sentence.``25%`,
      embed`The clip head-whole.wav, 1.8 seconds: the whole wave of the sentence, while the strip with both outlines stays on screen.`("samples/head-whole.wav"),
      say`Here is the harmonic part alone.`,
      embed`The clip head-harmonic.wav, 1.8 seconds: the harmonic part alone, while the strip stays on screen.`("samples/head-harmonic.wav"),
      say`And here is the aperiodic part alone.`,
      embed`The clip head-aperiodic.wav, 1.8 seconds: the aperiodic part alone, while the strip stays on screen.`("samples/head-aperiodic.wav"),
    ];
  },
});
