import { AulaChapter, embed, m, say, show } from "@beff/aula";

import {
  baseline,
  type Box,
  DIM,
  ENERGY,
  energyCurve,
  FAINT,
  frameX,
  hzY,
  INK,
  paragraph,
  PITCH,
  pitchCurve,
  sample,
  tokenStrip,
  VOICE,
  voicingBar,
  WAVE,
} from "./kit.ts";
import mainPitchFlatWav from "./samples/main-pitch-flat.wav";
import mainPitchOctaveUpWav from "./samples/main-pitch-octave-up.wav";
import mainPlainWav from "./samples/main-plain.wav";

const NOTES = "01-how-speech-is-made/notes.md";
const MODEL = "../src/aula_voice/model.py";
const SAMPLES = "../src/aula_voice/samples.py";

/** Frames in the time axis of the chapter: the main sample. */
const TOTAL = 218;
/** The octave axis: 60 to 500 Hz is 3.06 octaves, drawn 1.2 units for each octave. */
const OCTAVE_HEIGHT = Math.log2(500 / 60) * 1.2;
const PLOT: Box = { left: -5.2, right: 6, bottom: -1.6, top: -1.6 + OCTAVE_HEIGHT };
const STRIP: Box = { left: PLOT.left, right: PLOT.right, bottom: -3.1, top: -2.7 };

const text = (value: string, color: m.Color, fontSize = 28) => m.Text(value, { fontSize, color });
const at = (mob: m.Mobject, point: m.Point, edge: m.Point) => mob.moveTo(point, { alignedEdge: edge });

export default AulaChapter({
  id: "pitch",
  heading: say`Pitch`,
  metaphor:
    "a ladder of octaves: the pitch curve is a line on a ladder, and each rung is twice as high as the one below it.",
  camera: "off",
  timeline: () => {
    const main = sample("main-plain");
    const curve = (hz: (number | null)[], color: m.Color, box = PLOT) => pitchCurve(hz, box, TOTAL, color);

    const rung = (hz: number) => m.Line([PLOT.left, hzY(PLOT, hz)], [PLOT.right, hzY(PLOT, hz)]).setStroke(FAINT, { width: 2, opacity: 1 });
    const rungLabel = (hz: number) => at(text(`${hz} Hz`, DIM), [PLOT.left - 0.15, hzY(PLOT, hz)], m.RIGHT);
    const rung100 = m.VGroup(rung(100), rungLabel(100));
    const rung200 = m.VGroup(rung(200), rungLabel(200));
    const rung400 = m.VGroup(rung(400), rungLabel(400));

    const mainStrip = tokenStrip(main.tokens, STRIP, TOTAL, { symbols: false });
    const pitchName = at(text("pitch", DIM), [PLOT.left, PLOT.top + 0.3], m.LEFT);

    const plain = curve(main.hz, PITCH);
    const grey = curve(main.hz, DIM);
    const flat = curve(sample("main-pitch-flat").hz, PITCH);
    const up = curve(sample("main-pitch-octave-up").hz, PITCH);

    const tallest = main.hz.reduce<number>((best, v, i) => (v !== null && v > (main.hz[best] ?? 0) ? i : best), main.hz.findIndex((v) => v !== null));
    const tallestX = frameX(PLOT, TOTAL, tallest + 0.5);
    const tallestHz = main.hz[tallest]!;
    const arrowUp = m.Arrow([tallestX, hzY(PLOT, tallestHz)], [tallestX, hzY(PLOT, tallestHz * 2)], {
      buff: 0,
      color: INK,
      strokeWidth: 5,
    });

    const smallPitch: Box = { left: PLOT.left, right: PLOT.right, bottom: 1.05, top: PLOT.top };
    const voicingBox: Box = { left: PLOT.left, right: PLOT.right, bottom: 0.4, top: 0.7 };
    const energyBox: Box = { left: PLOT.left, right: PLOT.right, bottom: -0.55, top: 0.15 };
    const smallPitchCurve = curve(main.hz, PITCH, smallPitch);
    const voicing = voicingBar(main.voiced, voicingBox, TOTAL);
    const energy = energyCurve(main.energy, energyBox, TOTAL);
    const smallFloor = baseline(smallPitch);
    const energyFloor = baseline(energyBox);
    const smallRung200 = m.VGroup(
      m.Line([PLOT.left, hzY(smallPitch, 200)], [PLOT.right, hzY(smallPitch, 200)]).setStroke(FAINT, { width: 2, opacity: 1 }),
      at(text("200 Hz", DIM), [PLOT.left - 0.15, hzY(smallPitch, 200)], m.RIGHT),
    );
    const label = (value: string, box: Box, color: m.Color) =>
      at(text(value, color), [PLOT.left - 0.15, (box.top + box.bottom) / 2], m.RIGHT);
    const pitchNameSmall = at(text("pitch", DIM), [PLOT.left, smallPitch.top + 0.3], m.LEFT);
    const voicingName = label("voicing", voicingBox, DIM);
    const energyName = label("energy", energyBox, DIM);

    // Head + wave sit under the three curves (frame is only ~±7 units wide).
    const headCenter: m.Point = [-1.2, -1.4];
    const headBox = m
      .Rectangle({ width: 1.6, height: 1.0 })
      .setStroke(DIM, { width: 3, opacity: 1 })
      .setFill(FAINT, { opacity: 0.3 })
      .moveTo(headCenter);
    const headLabel = text("head", INK).moveTo(headCenter);
    const waveMini: Box = { left: 1.0, right: 5.0, bottom: -1.8, top: -1.0 };
    const waveOut = m.VMobject().setPointsAsCorners(Array.from({ length: 40 }, (_, i) => {
          const t = i / 39;
          const point: m.Point = [
            waveMini.left + t * (waveMini.right - waveMini.left),
            (waveMini.top + waveMini.bottom) / 2 + 0.22 * Math.sin(t * Math.PI * 6),
          ];
          return point;
        }))
      .setStroke(WAVE, { width: 3, opacity: 1 });
    const waveMiniName = at(text("wave", DIM), [waveMini.right + 0.2, (waveMini.top + waveMini.bottom) / 2], m.LEFT);
    const intoHead = m.VGroup(
      m.Arrow([PLOT.left + 1.2, (smallPitch.top + smallPitch.bottom) / 2], [headCenter[0]! - 0.2, headCenter[1]! + 0.55], {
        buff: 0,
        color: PITCH,
        strokeWidth: 3,
        tipLength: 0.12,
      }),
      m.Arrow([PLOT.left + 1.2, (voicingBox.top + voicingBox.bottom) / 2], [headCenter[0]! - 0.2, headCenter[1]!], {
        buff: 0,
        color: VOICE,
        strokeWidth: 3,
        tipLength: 0.12,
      }),
      m.Arrow([PLOT.left + 1.2, (energyBox.top + energyBox.bottom) / 2], [headCenter[0]! - 0.2, headCenter[1]! - 0.55], {
        buff: 0,
        color: ENERGY,
        strokeWidth: 3,
        tipLength: 0.12,
      }),
    );
    const outWave = m.Arrow([headCenter[0]! + 0.85, headCenter[1]!], [waveMini.left - 0.05, (waveMini.top + waveMini.bottom) / 2], {
      buff: 0,
      color: DIM,
      strokeWidth: 3,
      tipLength: 0.12,
    });

    return [
      paragraph`After Expand, the model predicts pitch, voicing and energy for each frame from the frame timeline.`({
        sources: [NOTES, MODEL],
      }),
      say`After Expand, the model predicts three curves for each frame: pitch, voicing and energy.`,
      say`Here is the predicted pitch curve for one sentence.`,
      show`An empty plot, the token strip of the plain sample under it with no symbols, and the pitch axis name at the left. The amber pitch curve of the plain sample draws from left to right, with gaps.``100%`((s) => {
        s.play(m.FadeIn(mainStrip, pitchName));
        s.play(m.Create(plain, { runTime: 2 }));
      }),

      paragraph`Inside the model pitch is the log of F0 — the fundamental frequency — against two hundred hertz; this picture draws it on an axis in octaves so a doubling is one equal step, and only where the sister voicing prediction marks the frame voiced.`({
        sources: [NOTES, MODEL],
      }),
      say`Inside the model, pitch is the log of F0, the fundamental frequency, against two hundred hertz. This picture draws height in octaves, and one octave is a doubling.`,
      show`Three faint horizontal rungs cross the plot at one hundred, two hundred and four hundred hertz, each with Hz at the left. They are one equal step apart.``75%`((s) => {
        s.play(m.FadeIn(rung200));
        s.play(m.FadeIn(rung400));
        s.play(m.FadeIn(rung100));
      }),
      say`The gaps are unvoiced frames.`,
      say`Here is the plain sample: the model's own predicted pitch.`,
      embed`The plain sample of the sentence, file main-plain.wav, 2.7 seconds, while the plain pitch curve and the token strip stay on screen.`(mainPlainWav),

      paragraph`To see what the head does with pitch, we keep everything else and replace only the predicted pitch before the head. These overrides are probes, not the model doing the edit on its own.`({
        sources: [NOTES, SAMPLES, MODEL],
      }),
      say`We keep everything else and replace only the predicted pitch before the head.`,
      say`This override is a probe of what the head does with pitch. The model does not make this edit on its own. First, make the curve flat.`,
      show`The plain curve turns grey and stays. An amber copy of it, made from the same frames, flattens in place into one horizontal line at the mean height of the voiced frames, with the same gaps.``30%`((s) => {
        s.add(grey);
        s.bringToBack(grey);
        s.play(m.Transform(plain, flat));
      }),

      paragraph`A flat pitch gives every voiced frame the mean of the prediction: the head gets a pitch number with no contour.`({
        sources: [NOTES, SAMPLES, MODEL],
      }),
      say`Every voiced frame gets the same pitch, the mean of the prediction. The head still gets a pitch number with no contour.`,
      say`Here is the sample with flat pitch.`,
      embed`The sample with a flat pitch, file main-pitch-flat.wav, 2.7 seconds, while the flat curve stays on screen.`(mainPitchFlatWav),

      paragraph`A shift of one octave moves the pitch value of every voiced frame and keeps the shape and the voiced frames.`({
        sources: [NOTES, SAMPLES, MODEL],
      }),
      say`Next, shift every voiced frame up by one octave.`,
      show`The flat line leaves. An amber copy of the grey curve slides up, whole, by exactly one rung.``100%`((s) => {
        s.play(m.Transform(plain, up, { runTime: 2 }));
      }),
      say`The shape and the voiced frames stay the same, and only the pitch value moves.`,
      show`A short vertical arrow, as long as the space between two rungs, joins one frame of the grey curve to the same frame of the amber one.``40%`((s) => {
        s.play(m.GrowArrow(arrowUp));
      }),

      paragraph`The head follows the pitch value as an input; the model does not make the shift on its own.`({
        sources: [NOTES, SAMPLES, MODEL],
      }),
      say`The head follows that pitch value as an input. The model does not make this shift on its own.`,
      say`Here is the sample one octave up.`,
      embed`The sample with the pitch one octave up, file main-pitch-octave-up.wav, 2.7 seconds, while the raised curve stays on screen.`(mainPitchOctaveUpWav),

      paragraph`Pitch, voicing and energy go into the head to make the wave. Each pitch edit overrode only the predicted pitch before that path.`({
        sources: [NOTES, MODEL, SAMPLES],
      }),
      say`Pitch, voicing and energy go into the head to make the wave.`,
      show`The raised curve and the outer rungs leave. The grey plain curve turns amber and settles into a shorter plot at the top, with the same data and the 200 rung. Under it, a teal voicing bar and a blue energy curve grow on the same time axis, each with its name: voicing and energy.``50%`((s) => {
        s.play(m.FadeOut(plain, arrowUp, rung100, rung400));
        s.play(
          m.Transform(grey, smallPitchCurve),
          m.ReplacementTransform(rung200, smallRung200),
          m.FadeIn(smallFloor),
          m.Transform(pitchName, pitchNameSmall),
        );
        s.play(m.FadeIn(voicing, voicingName, energyFloor), m.Create(energy, { runTime: 1.5 }), m.FadeIn(energyName));
      }),
      say`In each edit we overrode only the predicted pitch before the head.`,
      show`A grey head box grows to the right of the three curves. Coloured arrows from pitch, voicing and energy enter it; a green wave grows out on the right.``75%`((s) => {
        s.play(m.FadeIn(headBox, headLabel));
        s.play(...intoHead.submobjects.map((a) => m.GrowArrow(a)));
        s.play(m.GrowArrow(outWave), m.Create(waveOut), m.FadeIn(waveMiniName));
      }),
    ];
  },
});
