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

function chip(title: string, detail: string, x: number, y: number, color: m.Color = INK): m.Mobject {
  const box = greyBox(x, y, 3.4, 1.35, 0.4);
  const t = label(title, color, 22).moveTo([x, y + 0.28]);
  const d = label(detail, DIM, 18).moveTo([x, y - 0.32]);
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
      paragraph`The head is one box. It takes the frame state from the acoustic stack and the three curves — pitch, voicing and energy — and it writes the wave. Audio is twenty-four kilohertz. One frame is three hundred samples: twelve and a half milliseconds, eighty frames each second.`({
        sources: [NOTES, CODE, MODEL, ARCH],
      }),
      say`The head is one box.`,
      show`A grey box labelled head fades in at the centre. Under it a rate line: 24 kHz · 80 frames per second.``40%`((s) => {
        head = m.VGroup(
          greyBox(0, 0.6, 3.2, 2.2, 0.45),
          label("head", INK, 32).moveTo([0, 0.85]),
          label("24 kHz · 80 frames / s", DIM, 20).moveTo([0, 0.15]),
        );
        s.play(m.FadeIn(head));
      }),
      say`One frame is three hundred samples: twelve and a half milliseconds.`,
      show`A second rate line under the box: 1 frame = 300 samples = 12.5 ms.``30%`((s) => {
        const line = label("1 frame = 300 samples = 12.5 ms", DIM, 20).moveTo([0, -0.85]);
        head = m.VGroup(head, line);
        s.play(m.FadeIn(line));
      }),

      paragraph`For each frame the box gets one hundred ninety-two numbers from the acoustic stack, and three more: pitch, voicing and energy. The pitch is log F0 against two hundred hertz; voicing is zero or one; energy is a normalised log loudness.`({
        sources: [NOTES, CODE, MODEL],
      }),
      say`For each frame the box gets one hundred ninety-two numbers from the acoustic stack.`,
      show`On the left, a chip fades in: body, 192 per frame. A grey arrow grows into the head.``40%`((s) => {
        const body = chip("body", "192 per frame", -5.0, 1.3);
        const into = arrow([-3.25, 1.3], [-1.65, 0.9], DIM, 3);
        inputs = m.VGroup(body, into);
        s.play(m.FadeIn(body), m.GrowArrow(into));
      }),
      say`And three more: pitch, voicing and energy.`,
      show`Under the body chip, a condition chip fades in: pitch, voicing, energy — shape three. Three thin coloured arrows run into the head.``60%`((s) => {
        const one = chip("condition × 3", "pitch · voicing · energy", -5.0, -0.6);
        const a1 = arrow([-3.25, -0.3], [-1.65, 0.45], PITCH, 2);
        const a2 = arrow([-3.25, -0.6], [-1.65, 0.6], VOICE, 2);
        const a3 = arrow([-3.25, -0.9], [-1.65, 0.75], ENERGY, 2);
        const block = m.VGroup(one, a1, a2, a3);
        s.play(m.FadeIn(one), m.GrowArrow(a1), m.GrowArrow(a2), m.GrowArrow(a3));
        inputs = m.VGroup(inputs, block);
      }),

      paragraph`The box writes the wave: for each frame, three hundred new samples at twenty-four kilohertz, laid by an inverse STFT whose window is one thousand two hundred samples and whose hop is three hundred. Frame t covers samples three hundred t through three hundred t plus three hundred.`({
        sources: [NOTES, CODE, MODEL],
      }),
      say`The box writes the wave: for each frame, three hundred new samples.`,
      show`On the right, a green chip fades in: wave, 300 samples per frame. An arrow grows out of the head into it.``50%`((s) => {
        const out = arrow([1.65, 0.6], [3.25, 0.6], WAVE, 3);
        const wave = chip("wave", "300 samples / frame", 5.0, 0.6, WAVE);
        outputs = m.VGroup(out, wave);
        s.play(m.GrowArrow(out), m.FadeIn(wave));
      }),
      say`An inverse STFT lays those samples: window one thousand two hundred, hop three hundred.`,
      show`Under the wave chip, a dim note: iSTFT window 1,200 · hop 300.``30%`((s) => {
        const tip = label("iSTFT window 1,200 · hop 300", DIM, 18).moveTo([5.0, -0.5]);
        s.play(m.FadeIn(tip));
        outputs = m.VGroup(outputs, tip);
      }),
      say`The next chapters walk one frame through the inside of the box.`,
      show`A faint path under the head: pitch to source to STFT to trunk to iSTFT.``30%`((s) => {
        const path = label("pitch → source → STFT → trunk → iSTFT", FAINT, 18).moveTo([0, -2.2]);
        s.play(m.FadeIn(path), inputs.animate.setOpacity(0.75), outputs.animate.setOpacity(0.75));
      }),
    ];
  },
});
