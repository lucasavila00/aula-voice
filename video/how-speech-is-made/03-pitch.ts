import { defineChapter, embed, m, say, show } from "@beff/aula";

import {
  baseline,
  type Box,
  DIM,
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
  voicingBar,
} from "./kit.ts";

const NOTES = "how-speech-is-made/notes.md";
const MODEL = "../src/aula_voice/model.py";
const CONFIG = "../src/aula_voice/config.py";
const SAMPLES = "../src/aula_voice/samples.py";

/** Frames in the time axis of the chapter: the main sample, which the end sample shares. */
const TOTAL = 218;
/** The octave axis: 60 to 500 Hz is 3.06 octaves, drawn 1.2 units for each octave. */
const OCTAVE_HEIGHT = Math.log2(500 / 60) * 1.2;
const PLOT: Box = { left: -5.2, right: 6, bottom: -1.6, top: -1.6 + OCTAVE_HEIGHT };
const STRIP: Box = { left: PLOT.left, right: PLOT.right, bottom: -3.1, top: -2.7 };
const BRACKET_Y = -1.95;

const text = (value: string, color: m.Color, fontSize = 24) => m.Text(value, { fontSize, color });
const at = (mob: m.Mobject, point: m.Point, edge: m.Point) => mob.moveTo(point, { alignedEdge: edge });

export default defineChapter({
  heading: "Pitch",
  metaphor:
    "a ladder of octaves: the pitch curve is a line on a ladder, and each rung is twice as high as the one below it.",
  rows: () => {
    const main = sample("main-plain");
    const end = sample("end-plain");
    const curve = (hz: (number | null)[], color: m.Color, box = PLOT) => pitchCurve(hz, box, TOTAL, color);

    const rung = (hz: number) => m.Line([PLOT.left, hzY(PLOT, hz)], [PLOT.right, hzY(PLOT, hz)]).setStroke(FAINT, { width: 2, opacity: 1 });
    const rungLabel = (hz: number) => at(text(String(hz), DIM, 22), [PLOT.left - 0.15, hzY(PLOT, hz)], m.RIGHT);
    const rung100 = m.VGroup(rung(100), rungLabel(100));
    const rung200 = m.VGroup(rung(200), rungLabel(200));
    const rung400 = m.VGroup(rung(400), rungLabel(400));

    const mainStrip = tokenStrip(main.tokens, STRIP, TOTAL, { symbols: false });
    const endStrip = tokenStrip(end.tokens, STRIP, TOTAL, { symbols: false });
    const pitchName = at(text("pitch", DIM), [PLOT.left, PLOT.top + 0.3], m.LEFT);

    const plain = curve(main.hz, PITCH);
    const grey = curve(main.hz, DIM);
    const flat = curve(sample("main-pitch-flat").hz, PITCH);
    const up = curve(sample("main-pitch-octave-up").hz, PITCH);
    const down = curve(sample("main-pitch-octave-down").hz, PITCH);

    const lastEndX = frameX(PLOT, TOTAL, main.hz.findLastIndex((v) => v !== null) + 1);
    const flatLabel = at(text("184.7 Hz", PITCH), [lastEndX + 0.2, hzY(PLOT, 184.7)], m.LEFT);

    const tallest = main.hz.reduce<number>((best, v, i) => (v !== null && v > (main.hz[best] ?? 0) ? i : best), main.hz.findIndex((v) => v !== null));
    const tallestX = frameX(PLOT, TOTAL, tallest + 0.5);
    const tallestHz = main.hz[tallest]!;
    const arrow = (toHz: number) =>
      m.Arrow([tallestX, hzY(PLOT, tallestHz)], [tallestX, hzY(PLOT, toHz)], { buff: 0, color: INK, strokeWidth: 5 });
    const arrowUp = arrow(tallestHz * 2);
    const arrowDown = arrow(tallestHz / 2);

    const voicedFrames = end.hz.flatMap((v, i) => (v === null ? [] : [i]));
    const firstBent = voicedFrames[voicedFrames.length - 32]!;
    const lastBent = voicedFrames[voicedFrames.length - 1]!;
    const bx0 = frameX(PLOT, TOTAL, firstBent);
    const bx1 = frameX(PLOT, TOTAL, lastBent + 1);
    const bracket = m.Polyline([bx0, BRACKET_Y + 0.12], [bx0, BRACKET_Y], [bx1, BRACKET_Y], [bx1, BRACKET_Y + 0.12]).setStroke(INK, { width: 3, opacity: 1 });
    const bracketLabel = text("32 voiced frames", INK).moveTo([(bx0 + bx1) / 2, BRACKET_Y - 0.3]);

    const endPlain = curve(end.hz, PITCH);
    const endGrey = curve(end.hz, DIM);
    const endRise = curve(end.hz, PITCH);
    const fall = curve(sample("end-fall").hz, PITCH);
    const rise = curve(sample("end-rise").hz, PITCH);
    const endX = frameX(PLOT, TOTAL, lastBent + 1) + 0.15;
    const endLabel = (hz: number, color: m.Color) => at(text(`${hz} Hz`, color), [endX, hzY(PLOT, hz)], m.LEFT);
    const plainEnd = endLabel(109, DIM);
    const fallEnd = endLabel(77, PITCH);
    const riseEnd = endLabel(173, PITCH);

    const smallPitch: Box = { left: PLOT.left, right: PLOT.right, bottom: 0.57, top: PLOT.top };
    const voicingBox: Box = { left: PLOT.left, right: PLOT.right, bottom: -0.1, top: 0.3 };
    const energyBox: Box = { left: PLOT.left, right: PLOT.right, bottom: -1.4, top: -0.5 };
    const smallPitchCurve = curve(end.hz, PITCH, smallPitch);
    const voicing = voicingBar(end.voiced, voicingBox, TOTAL);
    const energy = energyCurve(end.energy, energyBox, TOTAL);
    const smallFloor = baseline(smallPitch);
    const energyFloor = baseline(energyBox);
    const smallRung200 = m.VGroup(
      m.Line([PLOT.left, hzY(smallPitch, 200)], [PLOT.right, hzY(smallPitch, 200)]).setStroke(FAINT, { width: 2, opacity: 1 }),
      at(text("200", DIM, 22), [PLOT.left - 0.15, hzY(smallPitch, 200)], m.RIGHT),
    );
    const label = (value: string, box: Box, color: m.Color) =>
      at(text(value, color), [PLOT.left - 0.15, (box.top + box.bottom) / 2], m.RIGHT);
    const pitchNameSmall = at(text("pitch", DIM), [PLOT.left, smallPitch.top + 0.3], m.LEFT);
    const voicingName = label("voicing", voicingBox, DIM);
    const energyName = label("energy", energyBox, DIM);

    return [
      paragraph`The model makes one pitch for each frame. It gives the value as a logarithm of the frequency, compared with two hundred hertz, so the curve is drawn on an axis in octaves, and only where the frame is voiced.`({
        sources: [NOTES, MODEL, CONFIG],
      }),
      say`The model makes a pitch for each frame. Here is the pitch of one sentence.`,
      show`An empty plot, the token strip of the plain sample under it with no symbols, and the pitch axis name at the left. The amber pitch curve of the plain sample draws from left to right, with gaps.``100%`((s) => {
        s.play(m.FadeIn(mainStrip, pitchName));
        s.play(m.Create(plain, { runTime: 2 }));
      }),
      say`The model gives the pitch as a logarithm of the frequency, compared with two hundred hertz.`,
      show`One faint horizontal rung crosses the plot at two hundred hertz, with its number at the left.``25%`((s) => {
        s.play(m.FadeIn(rung200));
      }),
      say`We draw it in octaves: one octave is a doubling.`,
      show`Two more rungs appear, one above the first at four hundred hertz and one below it at one hundred hertz, each with its number at the left. They are one equal step apart.``25%`((s) => {
        s.play(m.FadeIn(rung400), m.FadeIn(rung100));
      }),
      say`The curve has gaps. We draw it only where the voice is on. A frame like that is voiced, as in a vowel.`,
      say`Here is the plain sample.`,
      embed`The plain sample of the sentence, file main-plain.wav, 2.7 seconds, while the plain pitch curve stays on screen.`("samples/main-plain.wav"),

      paragraph`A one-part change: the plain curve stays as the grey reference, and one edited copy shows what changes. A flat curve has one pitch. An octave is a fixed step on the octave axis, up or down.`({
        sources: [NOTES, SAMPLES],
      }),
      say`Now we change only this curve, on the same sentence.`,
      say`First, make it flat.`,
      show`The plain curve turns grey and stays. An amber copy of it, made from the same frames, flattens in place into one horizontal line at the mean height of the voiced frames, with the same gaps.``60%`((s) => {
        s.add(grey);
        s.bringToBack(grey);
        s.play(m.Transform(plain, flat));
      }),
      say`Every voiced frame gets the mean height of the curve, one hundred eighty-four point seven hertz.`,
      show`The text 184.7 Hz appears at the right end of the flat line.``25%`((s) => {
        s.play(m.FadeIn(flatLabel));
      }),
      say`Here is the sample with a flat pitch.`,
      embed`The sample with a flat pitch, file main-pitch-flat.wav, 2.7 seconds, while the flat curve stays on screen.`("samples/main-pitch-flat.wav"),
      say`Next, one octave up. Twelve semitones is one octave, and every voiced frame moves by the same distance.`,
      show`The flat line and its text leave. An amber copy of the grey curve slides up, whole, by exactly one rung. A short vertical arrow, as long as the space between two rungs, joins one frame of the grey curve to the same frame of the amber one.``25%`((s) => {
        s.play(m.FadeOut(flatLabel), m.Transform(plain, up));
        s.play(m.GrowArrow(arrowUp));
      }),
      say`Here is the sample one octave up.`,
      embed`The sample with the pitch one octave up, file main-pitch-octave-up.wav, 2.7 seconds, while the raised curve stays on screen.`("samples/main-pitch-octave-up.wav"),
      say`One octave down is the same distance, the other way.`,
      show`The amber curve slides down, past the grey one, by one rung below it. The arrow turns to point down and is again as long as one rung.``25%`((s) => {
        s.play(m.Transform(plain, down), m.Transform(arrowUp, arrowDown));
      }),
      say`Here is the sample one octave down.`,
      embed`The sample with the pitch one octave down, file main-pitch-octave-down.wav, 2.7 seconds, while the lowered curve stays on screen.`("samples/main-pitch-octave-down.wav"),

      paragraph`The same edit can touch only the end of a sentence. The pitch of the last thirty-two voiced frames bends in a straight line, and the curves end in three different ways.`({
        sources: [NOTES, SAMPLES],
      }),
      say`Now a shorter sentence. We change only its end: the last thirty-two voiced frames, four tenths of a second of voice.`,
      show`The amber and grey curves of the first sentence leave, except the grey plain curve, which turns into the amber plain curve of the second sentence on the same axis and at the same frame width, and the token strip becomes the strip of the second sentence. The rungs stay. A bracket under the new curve covers the last thirty-two voiced frames, from the first of them to the last (frames 47 to 110, found from the data), so it also covers the gaps between them. Its text is 32 voiced frames.``40%`((s) => {
        s.play(m.FadeOut(plain, arrowUp), m.ReplacementTransform(grey, endPlain), m.ReplacementTransform(mainStrip, endStrip), { runTime: 1.5 });
        s.play(m.FadeIn(bracket, bracketLabel));
      }),
      say`Here is the plain sample of this sentence.`,
      embed`The plain sample of the short sentence, file end-plain.wav, 2.1 seconds, while its plain pitch curve and the bracket stay on screen.`("samples/end-plain.wav"),
      say`A fall of six semitones, in a straight line, ends at seventy-seven hertz. The plain curve ends at one hundred nine.`,
      show`The plain curve turns grey. An amber copy of it bends down in a straight line over the voiced frames of the bracket, from the plain value to the text 77 Hz at its last voiced frame. The text 109 Hz sits at the end of the grey curve. Before the bracket the two curves are the same.``25%`((s) => {
        s.add(endGrey);
        s.bringToBack(endGrey);
        s.play(m.FadeIn(plainEnd), m.Transform(endPlain, fall), m.FadeIn(fallEnd));
      }),
      say`Here is the sample with the fall at the end.`,
      embed`The sample with the fall at the end, file end-fall.wav, 2.1 seconds, while the falling curve to 77 Hz stays on screen.`("samples/end-fall.wav"),
      say`A rise of eight semitones ends at one hundred seventy-three.`,
      show`A second amber copy bends up in the same way over the voiced frames of the bracket, to the text 173 Hz at its last voiced frame, and the first copy stays.``25%`((s) => {
        s.add(endRise);
        s.play(m.Transform(endRise, rise), m.FadeIn(riseEnd));
      }),
      say`Here is the sample with the rise at the end.`,
      embed`The sample with the rise at the end, file end-rise.wav, 2.1 seconds, while the rising curve to 173 Hz stays on screen next to the falling one.`("samples/end-rise.wav"),

      paragraph`The head receives three curves, and each edit changes one of them.`({
        sources: [NOTES, MODEL],
      }),
      say`The head is the part that makes the wave. It gets three curves: pitch, voicing and energy.`,
      show`The fall and the rise copies, their texts, the bracket and the outer rungs leave. The grey plain curve turns amber and settles into a shorter plot at the top, with the same data and the 200 rung. Under it, a teal voicing bar and a blue energy curve grow on the same time axis, each with its name: voicing and energy.``50%`((s) => {
        s.play(
          m.FadeOut(endPlain, endRise, plainEnd, fallEnd, riseEnd, bracket, bracketLabel, rung100, rung400),
        );
        s.play(
          m.Transform(endGrey, smallPitchCurve),
          m.ReplacementTransform(rung200, smallRung200),
          m.FadeIn(smallFloor),
          m.Transform(pitchName, pitchNameSmall),
        );
        s.play(m.FadeIn(voicing, voicingName, energyFloor), m.Create(energy, { runTime: 1.5 }), m.FadeIn(energyName));
      }),
      say`In each edit we changed one of them, and nothing else.`,
    ];
  },
});
