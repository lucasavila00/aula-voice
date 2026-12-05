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

const NOTES = "03-the-head/notes.md";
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
    let rates: m.Mobject;
    let inputs: m.Mobject;
    let outputs: m.Mobject;

    return [
      paragraph`Video one left the head as a grey box. Video two opened the body that feeds it: Expand, frame transformer A for the three curves, and frame transformer B for the one-hundred-ninety-two-number body input. This video opens only the head.`({
        sources: [NOTES, CODE, MODEL, V1, "02-the-body/notes.md"],
      }),
      say`Video one left the head as a grey box.`,
      show`A grey box labelled head fades in at the centre.``25%`((s) => {
        head = m.VGroup(greyBox(0, 0.6, 3.2, 2.2, 0.45), label("head", INK, 32).moveTo([0, 0.6]));
        s.play(m.FadeIn(head));
      }),
      say`Video two opened the body that feeds it: Expand, frame transformer A for the three curves, and frame transformer B for the body input.`,
      show`A faint strip on the left labelled body: Expand → A → B → 192. An arrow runs from it into the head.``50%`((s) => {
        const strip = chip("body (video 2)", "Expand → A → B → 192", -5.0, 0.6, DIM);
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
        rates = m.VGroup(r1, r2);
        s.play(m.FadeIn(rates));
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

      paragraph`The head writes the wave with an inverse short-time Fourier transform. A short-time Fourier transform, or STFT, reads a short window of samples as frequency bins; the inverse STFT turns bins back into samples. The window is one thousand two hundred samples — fifty milliseconds. That length sets the frequency resolution: six hundred and one bins from zero to twelve kilohertz, spaced twenty hertz apart (one plus half of one thousand two hundred).`({
        sources: [NOTES, CODE, MODEL],
      }),
      say`The head writes the wave with an inverse short-time Fourier transform.`,
      show`On the right, a green chip fades in: wave out. An arrow grows out of the head into it.``40%`((s) => {
        const out = arrow([1.65, 0.6], [3.15, 0.6], WAVE, 3);
        const wave = chip("wave", "300 samples / frame", 5.0, 0.6, WAVE);
        outputs = m.VGroup(out, wave);
        s.play(m.GrowArrow(out), m.FadeIn(wave));
      }),
      say`An STFT reads a short window of samples as frequency bins. The inverse turns bins back into samples.`,
      say`The window is one thousand two hundred samples — fifty milliseconds. That length sets how finely frequency is split.`,
      show`The left chips and the rate lines under the head fade. A schematic window bar of 1,200 samples appears under the head, with the note 50 ms.``50%`((s) => {
        s.play(inputs.animate.setOpacity(0.25), m.FadeOut(rates));
        const bar = m
          .Rectangle({ width: 5.5, height: 0.35 })
          .setStroke(INK, { width: 2, opacity: 1 })
          .setFill(FAINT, { opacity: 0.5 })
          .moveTo([0, -1.55]);
        const winName = label("window 1,200 samples = 50 ms", DIM, 18).moveTo([0, -2.05]);
        outputs = m.VGroup(outputs, bar, winName);
        s.play(m.FadeIn(bar, winName));
      }),
      say`That gives six hundred and one bins from zero to twelve kilohertz, spaced twenty hertz apart.`,
      show`A frequency axis grows above the window: 601 bins · 20 Hz each.``40%`((s) => {
        const axis = m.Line([-2.75, -0.95], [2.75, -0.95]).setStroke(DIM, { width: 2, opacity: 1 });
        const ticks = m.VGroup(
          ...Array.from({ length: 12 }, (_, i) => {
            const x = -2.75 + (i / 11) * 5.5;
            return m.Line([x, -0.95], [x, -0.8]).setStroke(DIM, { width: 1.5, opacity: 1 });
          }),
        );
        const bins = label("601 bins · 20 Hz apart · 0–12 kHz", ENERGY, 16).moveTo([0, -0.55]);
        s.play(m.Create(axis), m.FadeIn(ticks, bins));
        outputs = m.VGroup(outputs, axis, ticks, bins);
      }),

      paragraph`The hop is three hundred samples: how far the window slides each step. One model frame is one hop — twelve and a half milliseconds at twenty-four kilohertz — so the head writes three hundred new samples per frame. A Hann window shapes each frame; overlapping frames are added and divided by the window sum, so the joins stay smooth.`({
        sources: [NOTES, CODE, MODEL],
      }),
      say`The hop is three hundred samples: how far the window slides each step.`,
      show`A shorter amber hop mark of 300 samples slides along under the long window bar.``40%`((s) => {
        const hop = m
          .Rectangle({ width: 1.4, height: 0.5 })
          .setStroke(PITCH, { width: 2, opacity: 1 })
          .setFill(PITCH, { opacity: 0.25 })
          .moveTo([-1.8, -1.55]);
        const hopName = label("hop 300 = 12.5 ms = 1 frame", PITCH, 16).moveTo([0, -2.55]);
        s.play(m.FadeIn(hop, hopName));
        s.play(hop.animate.shift([2.2, 0]));
        outputs = m.VGroup(outputs, hop, hopName);
      }),
      say`One model frame is one hop, so the head writes three hundred new samples per frame.`,
      say`A Hann window shapes each frame. Overlapping frames are added and divided by the window sum, so the joins stay smooth.`,
      show`Two faint overlapping window outlines blend into a short green wave stub on the right.``50%`((s) => {
        const o1 = m
          .Rectangle({ width: 2.2, height: 0.7 })
          .setStroke(DIM, { width: 1.5, opacity: 0.7 })
          .setFill(FAINT, { opacity: 0.2 })
          .moveTo([3.6, -1.55]);
        const o2 = o1.copy().shift([0.7, 0]);
        const tip = label("Hann · overlap-add", WAVE, 16).moveTo([4.2, -2.3]);
        s.play(m.FadeIn(o1, o2, tip));
        outputs = m.VGroup(outputs, o1, o2, tip);
      }),
      say`The next chapters walk one frame through the inside: a pitch source, then a trunk that edits magnitude and phase in each bin.`,
      show`A faint path under the picture: pitch → source → STFT → trunk → inverse STFT.``25%`((s) => {
        const path = label("pitch → source → STFT → trunk → inverse STFT", FAINT, 16).moveTo([0, 2.0]);
        s.play(m.FadeIn(path));
      }),
    ];
  },
});
