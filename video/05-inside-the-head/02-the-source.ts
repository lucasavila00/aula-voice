import { defineChapter, say, show } from "@beff/aula";

import { paragraph } from "./kit.ts";

const NOTES = "05-inside-the-head/notes.md";
const DATA = "05-inside-the-head/head.json";
const MODEL = "../src/aula_voice/model.py";
const CONFIG = "../src/aula_voice/config.py";

export default defineChapter({
  heading: "The source joins",
  metaphor: "the pitch of the frame grows a comb of harmonics on the frequency axis, and the comb is poured into the channel column",
  camera: "drift",
  rows: () => {
    return [
      paragraph`From the pitch curve alone, the head builds a harmonic source: a sum of sines at whole multiples of F0.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`The pitch of this frame gives a fundamental frequency, F0, of two hundred and three hertz.`,
      show`An amber label "F0 = 203 Hz" rises at the upper left, out of a small copy of the marked frame.``25%`,
      say`From the pitch curve alone, the head builds a source, a sum of sines at F0, two times F0, three times F0, and up.`,
      show`The real 600 samples of the source around frame 66 draw as an amber line across the upper middle.``100%`,

      paragraph`The harmonics keep their full level up to two thousand five hundred hertz, then fade over one octave to zero at five thousand hertz.`({
        sources: [NOTES, MODEL, CONFIG],
      }),
      say`The harmonics keep their full level up to two thousand five hundred hertz.`,
      show`The bin axis appears under the source line, from 0 to 12 kHz, with its amber dashed line at 2.5 kHz.``30%`,
      say`Above that edge they fade over one octave, and at five thousand hertz they stop.`,
      show`The faint amber line at 5 kHz appears, and the band between the two lines fills with a faint amber shade that fades to the right.``40%`,

      paragraph`An STFT splits a window of six hundred source samples into frequencies.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`An STFT, a short-time Fourier transform, takes a window of six hundred source samples around the frame.`,
      show`A grey bracket spans the whole amber source line: the 600 samples of the window of frame 66.``30%`,
      say`It splits these samples into frequencies.`,
      show`The grey bracket leaves, the amber source line fades, and the amber curve of the source's log magnitude (real, 301 bins) draws over the bin axis from left to right.``100%`,

      paragraph`The STFT gives three hundred and one frequency bins, forty hertz apart, and the harmonics light every fifth bin.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`The STFT gives three hundred and one frequency bins, forty hertz apart.`,
      show`The amber curve becomes 301 thin amber bars, one for each bin, over the bin axis.``40%`,
      say`The harmonics light every fifth bin, and the source is empty above five thousand one hundred hertz.`,
      show`Small amber dots mark the tallest bars, one every fifth bin up to the 5 kHz line; right of it the bars lie flat on their floor.``40%`,

      paragraph`Each bin gives three numbers, and a linear layer maps the nine hundred and three numbers to two hundred fifty-six channels.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`Each bin gives three numbers: its log magnitude, and the cosine and the sine of its phase.`,
      show`Two thin amber rows (the real cosine and sine of each bin) appear under the curve.``40%`,
      say`A linear layer maps these nine hundred and three numbers to two hundred fifty-six channels.`,
      show`The three amber rows funnel to the right into an amber column of 256 ticks (the real output of the linear layer).``50%`,

      paragraph`The source channels add to the channels of the input layer, and a layer norm puts the sum on one scale.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`The head adds these channels to the output of the first layer.`,
      show`A white column (the real output of the input layer) appears beside the amber one; the amber column slides onto it, and the two become one white column (the real sum).``60%`,
      say`A layer norm then puts the sum on one scale.`,
      show`The white column rescales in place to the real values after the layer norm.``30%`,
    ];
  },
});
