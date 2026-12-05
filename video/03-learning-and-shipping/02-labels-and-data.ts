import { defineChapter, m, say, show } from "@beff/aula";

import {
  baseline,
  DIM,
  FAINT,
  frames,
  INK,
  LABEL,
  paragraph,
  PITCH,
  pitchCurve,
  teacher,
  tokenStrip,
  type Box,
} from "./kit.ts";

const T = teacher();
const TOTAL = frames(T);
const LEFT = -5.0;
const RIGHT = 5.6;
const NAME_X = -6.8;

const plot = (bottom: number, top: number): Box => ({ left: LEFT, right: RIGHT, bottom, top });
const name = (text: string, y: number, color: m.Color = INK, fontSize = 26): m.Mobject =>
  m.Text(text, { fontSize, color }).moveTo([NAME_X, y], { alignedEdge: m.LEFT });

const chip = (text: string, center: m.Point, width: number): m.Mobject => {
  const rect = m
    .Rectangle({ width, height: 0.7 })
    .setStroke(DIM, { width: 3, opacity: 1 })
    .setFill(FAINT, { opacity: 0.35 })
    .moveTo(center);
  const label = m.Text(text, { fontSize: 24, color: INK }).moveTo(center);
  return m.VGroup(rect, label);
};

export default defineChapter({
  heading: "Labels and data",
  metaphor: "a timeline of label choices that ends in one data set, with pitch and duration windows aligned to the same tokens.",
  rows: () => {
    const steps = [
      chip("runs 0–3", [-4.2, 2.4], 2.4),
      chip("run 4", [-0.6, 2.4], 1.8),
      chip("run 5", [2.4, 2.4], 1.8),
      chip("run 6", [5.2, 2.4], 1.8),
    ];
    const arrows = [
      m.Arrow([-3.0, 2.4], [-1.5, 2.4], { color: DIM, strokeWidth: 4, buff: 0.08 }),
      m.Arrow([0.3, 2.4], [1.5, 2.4], { color: DIM, strokeWidth: 4, buff: 0.08 }),
      m.Arrow([3.3, 2.4], [4.3, 2.4], { color: DIM, strokeWidth: 4, buff: 0.08 }),
    ];
    const stepLabels = [
      m.Text("trackers", { fontSize: 22, color: LABEL }).moveTo([-4.2, 1.85]),
      m.Text("Kokoro F0", { fontSize: 22, color: PITCH }).moveTo([-0.6, 1.85]),
      m.Text("phonevoice", { fontSize: 22, color: DIM }).moveTo([2.4, 1.85]),
      m.Text("same labels", { fontSize: 22, color: DIM }).moveTo([5.2, 1.85]),
    ];

    const pitchBox = plot(-0.2, 1.4);
    const basePitch = baseline(pitchBox);
    const amber = pitchCurve(T.kokoro_hz, pitchBox, TOTAL, PITCH, 5);
    const red = pitchCurve(T.pyin_hz, pitchBox, TOTAL, LABEL, 3);
    red.setZIndex(5);
    const pitchTitle = name("pitch labels", 0.6);
    const kokoroTag = name("Kokoro F0", 0.1, PITCH, 22);
    const flag = m.Text("--pitch-labels kokoro", { fontSize: 26, color: INK }).moveTo([0, -1.0]);
    const vowelOff = m.Text("voiced_vowels: false", { fontSize: 24, color: DIM }).moveTo([0, -1.55]);

    const setBox = chip("full-012-kokoro-f0-phonevoice-durfix", [0, 2.35], 9.2);
    const ownSound = chip("own-sound", [0, 1.35], 3.2);
    const stripLate = tokenStrip(T.tokens, plot(-0.2, 0.4), TOTAL, { symbols: false });
    const stripLateName = name("Kokoro late", 0.1, LABEL, 22);
    const stripOwn = tokenStrip(T.tokens, plot(-1.7, -1.1), TOTAL, { symbols: false });
    const stripOwnName = name("own-sound", -1.4, PITCH, 22);
    const shiftArrow = m.Arrow([0, -0.35], [0, -0.95], { color: DIM, strokeWidth: 5, buff: 0.05 });
    const errStart = m.Text("start −2 ms", { fontSize: 28, color: INK }).moveTo([-3.2, -2.6]);
    const errEnd = m.Text("end +6 ms", { fontSize: 28, color: INK }).moveTo([2.8, -2.6]);

    return [
      paragraph`Pitch labels moved from pitch trackers on Kokoro's audio (runs 0 to 3) to Kokoro's own F0 (run 4), then to phoneme voicing with that F0 (run 5); run 6 keeps --pitch-labels kokoro and turns the vowel rule off.`({
        sources: [
          "03-learning-and-shipping/notes.md",
          "../docs/model.md",
          "../docs/adr/001-run-6-narrator-head.md",
        ],
      }),
      say`Pitch labels changed from run to run.`,
      show`Four grey chips appear in a row under the heading: runs 0 to 3, run 4, run 5 and run 6, with short grey arrows between them. Texts on screen: 4.``25%`((s) => {
        s.play(m.FadeIn(...steps), { lagRatio: 0.2, runTime: 1.8 });
        s.play(...arrows.map((a) => m.GrowArrow(a)));
      }),
      say`Runs zero to three used a tracker on Kokoro's audio.`,
      show`Under the first chip, the red word trackers fades in. Texts on screen: 5.``25%`((s) => {
        s.play(m.FadeIn(stepLabels[0]!));
      }),
      say`Run 4 took Kokoro's own pitch curve instead.`,
      show`Under run 4, the amber words Kokoro F0 fade in. Texts on screen: 6.``25%`((s) => {
        s.play(m.FadeIn(stepLabels[1]!));
      }),
      say`Run 5 kept that pitch, and took voicing from the sounds of the tokens.`,
      show`Under run 5, the word phonevoice fades in. Texts on screen: 7.``25%`((s) => {
        s.play(m.FadeIn(stepLabels[2]!));
      }),
      say`Run 6 keeps those labels.`,
      show`Under run 6, the words same labels fade in. Texts on screen: 8.``25%`((s) => {
        s.play(m.FadeIn(stepLabels[3]!));
      }),

      paragraph`Training uses --pitch-labels kokoro: F0 from Kokoro's own curve and voicing from the phonemes. Config.voiced_vowels is false, so the release config has an empty vowel_ids list.`({
        sources: [
          "03-learning-and-shipping/notes.md",
          "../docs/model.md",
          "../docs/arch/run-6-arm-23.md",
        ],
      }),
      say`Here is the flag that run 6 trains with.`,
      show`The four chips and their labels leave. A pitch plot opens: Kokoro's amber curve draws, and a faint red tracker curve sits behind it for contrast, with the names pitch labels and Kokoro F0. Texts on screen: 4.``50%`((s) => {
        s.play(m.FadeOut(...steps, ...arrows, ...stepLabels));
        s.play(m.FadeIn(basePitch, pitchTitle), m.Create(amber), m.Create(red), m.FadeIn(kokoroTag));
      }),
      say`Pitch labels kokoro: the pitch comes from Kokoro's own curve.`,
      show`The flag text --pitch-labels kokoro fades in under the plot. Texts on screen: 5.``40%`((s) => {
        s.play(m.FadeIn(flag));
      }),
      say`Voicing comes from the phonemes. The vowel rule is off.`,
      show`Under the flag, voiced_vowels: false fades in. The red tracker curve fades out, so only Kokoro's amber curve stays. Texts on screen: 5.``40%`((s) => {
        s.play(m.FadeOut(red), m.FadeIn(vowelOff));
      }),

      paragraph`Kokoro's duration windows are one token late. The set full-012-kokoro-f0-phonevoice-durfix corrects them; Config.duration_labels is own-sound, so each token's window holds that token's sound. Against the aligner, the word-error medians are minus two milliseconds at the start and plus six at the end.`({
        sources: [
          "03-learning-and-shipping/notes.md",
          "../docs/model.md",
          "../docs/adr/001-run-6-narrator-head.md",
          "../src/aula_voice/data/durfix.py",
        ],
      }),
      say`Kokoro's windows are one token late. The training set fixes that.`,
      show`The pitch plot and its labels leave. A wide chip named full-012-kokoro-f0-phonevoice-durfix appears at the top. Texts on screen: 1.``40%`((s) => {
        s.play(m.FadeOut(basePitch, amber, pitchTitle, kokoroTag, flag, vowelOff));
        s.play(m.FadeIn(setBox));
      }),
      say`Its duration labels are own-sound: each window holds that token's sound.`,
      show`A chip named own-sound fades in under the set name. Below it, Kokoro's token strip appears as violet boxes, named Kokoro late. Texts on screen: 3.``50%`((s) => {
        s.play(m.FadeIn(ownSound));
        s.play(m.FadeIn(stripLate, stripLateName));
      }),
      say`The fix shifts each window onto its own sound.`,
      show`A grey arrow grows down from the late strip. A second strip, named own-sound, grows under it: the same token boxes on the same time axis, standing for the corrected windows. Texts on screen: 4.``50%`((s) => {
        s.play(m.GrowArrow(shiftArrow));
        s.play(m.FadeIn(stripOwn, stripOwnName));
      }),
      say`Against the aligner, the word errors have medians of minus two milliseconds at the start, and plus six at the end.`,
      show`Two numbers fade in under the strips: start minus two milliseconds on the left, end plus six milliseconds on the right. Texts on screen: 6.``40%`((s) => {
        s.play(m.FadeIn(errStart, errEnd));
      }),
    ];
  },
});
