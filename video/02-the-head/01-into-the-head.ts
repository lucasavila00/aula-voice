import { defineChapter, m, say, show } from "@beff/aula";

import {
  arrow,
  DIM,
  ENERGY,
  FAINT,
  greyBox,
  INK,
  label,
  paragraph,
  PITCH,
  VOICE,
  WAVE,
} from "./kit.ts";

const NOTES = "02-the-head/notes.md";
const MODEL = "../docs/model.md";
const CODE = "../src/aula_voice/model.py";
const ARCH = "../docs/arch/run-6-arm-23.md";
const V1 = "01-how-speech-is-made/notes.md";

function chip(title: string, detail: string, x: number, y: number, color: m.Color = INK): m.Mobject {
  const box = greyBox(x, y, 3.6, 1.45, 0.4);
  const t = label(title, color, 20).moveTo([x, y + 0.32]);
  const d = label(detail, DIM, 16).moveTo([x, y - 0.32]);
  return m.VGroup(box, t, d);
}

export default defineChapter({
  heading: "The head as a box",
  metaphor:
    "one grey box with a rate written on it: eighty frames a second in, three hundred samples per frame out, at twenty-four kilohertz.",
  rows: () => {
    let head: m.Mobject;
    let inputs: m.Mobject;
    let outputs: m.Mobject;

    return [
      paragraph`Video one left the head as a grey box after the tokens, their lengths and the three curves. Everything before that box — encoder, durations, expand and the two frame transformers — is the body of the model. This video opens only the head.`({
        sources: [NOTES, CODE, MODEL, V1],
      }),
      say`Video one left the head as a grey box after the tokens, their lengths and the three curves.`,
      show`A grey box labelled head fades in at the centre.``25%`((s) => {
        head = m.VGroup(greyBox(0, 0.6, 3.2, 2.2, 0.45), label("head", INK, 32).moveTo([0, 0.6]));
        s.play(m.FadeIn(head));
      }),
      say`Everything before that box — the encoder, the durations, expand and the two frame transformers — is the body of the model.`,
      show`A faint strip on the left labelled body: tokens → lengths → curves. An arrow runs from it into the head.``50%`((s) => {
        const strip = chip("body (before the head)", "tokens → lengths → curves", -5.0, 0.6, DIM);
        const into = arrow([-3.15, 0.6], [-1.65, 0.6], DIM, 3);
        inputs = m.VGroup(strip, into);
        s.play(m.FadeIn(strip), m.GrowArrow(into));
      }),
      say`This video opens only the head.`,

      paragraph`Audio is twenty-four kilohertz. One frame is three hundred samples: twelve and a half milliseconds, eighty frames each second. For each frame the head gets two things: a body vector of one hundred ninety-two numbers, and the three curves.`({
        sources: [NOTES, CODE, MODEL, ARCH],
      }),
      say`Audio is twenty-four kilohertz. One frame is three hundred samples: twelve and a half milliseconds.`,
      show`Under the head, two rate lines: 24 kHz · 80 frames / s, and 1 frame = 300 samples = 12.5 ms.``40%`((s) => {
        const r1 = label("24 kHz · 80 frames / s", DIM, 18).moveTo([0, -0.75]);
        const r2 = label("1 frame = 300 samples = 12.5 ms", DIM, 18).moveTo([0, -1.2]);
        s.play(m.FadeIn(r1, r2));
        head = m.VGroup(head, r1, r2);
      }),

      paragraph`The body vector is not the raw token embedding. Tokens were already expanded to a frame timeline and run through frame transformer B — the acoustic stack. That stack writes one hundred ninety-two numbers for each frame. We call that vector the body input to the head.`({
        sources: [NOTES, CODE, MODEL, ARCH],
      }),
      say`The body vector is not the raw token embedding.`,
      show`The left strip changes: body input, 192 per frame — from frame transformer B.``50%`((s) => {
        const next = chip("body input", "192 · frame transformer B", -5.0, 1.4);
        s.play(m.FadeOut(inputs));
        const into = arrow([-3.15, 1.4], [-1.65, 0.9], DIM, 3);
        inputs = m.VGroup(next, into);
        s.play(m.FadeIn(next), m.GrowArrow(into));
      }),
      say`Tokens were already expanded to a frame timeline and run through frame transformer B. That stack writes one hundred ninety-two numbers for each frame.`,
      say`We call that vector the body input to the head.`,

      paragraph`With it come the three curves, the condition: pitch as log F0 against two hundred hertz, voicing as zero or one, and energy as a normalised log loudness. F0 means the fundamental frequency — how high the voice is.`({
        sources: [NOTES, CODE, MODEL],
      }),
      say`With it come the three curves: pitch, voicing and energy.`,
      show`Under the body chip, a condition chip fades in: pitch · voicing · energy. Three thin coloured arrows run into the head.``60%`((s) => {
        const one = chip("condition × 3", "pitch · voicing · energy", -5.0, -0.5);
        const a1 = arrow([-3.15, -0.2], [-1.65, 0.45], PITCH, 2);
        const a2 = arrow([-3.15, -0.5], [-1.65, 0.6], VOICE, 2);
        const a3 = arrow([-3.15, -0.8], [-1.65, 0.75], ENERGY, 2);
        const block = m.VGroup(one, a1, a2, a3);
        s.play(m.FadeIn(one), m.GrowArrow(a1), m.GrowArrow(a2), m.GrowArrow(a3));
        inputs = m.VGroup(inputs, block);
      }),
      say`Pitch is log F0 against two hundred hertz. F0 means the fundamental frequency — how high the voice is.`,

      paragraph`The head writes the wave: three hundred new samples per frame. It does that with an inverse short-time Fourier transform — an inverse STFT — whose window is one thousand two hundred samples and whose hop is three hundred. A short-time Fourier transform, or STFT, reads a short window of wave as frequency bins; the inverse STFT turns bins back into samples.`({
        sources: [NOTES, CODE, MODEL],
      }),
      say`The head writes the wave: three hundred new samples per frame.`,
      show`On the right, a green chip fades in: wave, 300 samples per frame. An arrow grows out of the head into it.``50%`((s) => {
        const out = arrow([1.65, 0.6], [3.15, 0.6], WAVE, 3);
        const wave = chip("wave", "300 samples / frame", 5.0, 0.6, WAVE);
        outputs = m.VGroup(out, wave);
        s.play(m.GrowArrow(out), m.FadeIn(wave));
      }),
      say`It uses an inverse short-time Fourier transform: window one thousand two hundred, hop three hundred.`,
      show`Under the wave chip, a dim note: inverse STFT · window 1,200 · hop 300.``30%`((s) => {
        const tip = label("inverse STFT · window 1,200 · hop 300", DIM, 16).moveTo([5.0, -0.5]);
        s.play(m.FadeIn(tip));
        outputs = m.VGroup(outputs, tip);
      }),
      say`A short-time Fourier transform reads a short window of wave as frequency bins. The inverse turns bins back into samples.`,
      say`The next chapters walk one frame through the inside: a pitch source, then a trunk that edits the spectrum.`,
      show`A faint path under the head: pitch → source → STFT → trunk → inverse STFT.``30%`((s) => {
        const path = label("pitch → source → STFT → trunk → inverse STFT", FAINT, 16).moveTo([0, -2.3]);
        s.play(m.FadeIn(path), inputs.animate.setOpacity(0.75), outputs.animate.setOpacity(0.75));
      }),
    ];
  },
});
