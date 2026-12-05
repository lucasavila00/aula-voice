import { defineChapter, embed, m, pronounce, say, show } from "@beff/aula";

import {
  DIM,
  ENERGY,
  FAINT,
  INK,
  PITCH,
  VOICE,
  WAVE,
  baseline,
  energyCurve,
  energyY,
  frameX,
  frames,
  paragraph,
  sample,
  voicingBar,
  waveShape,
} from "./kit.ts";
import type { Box } from "./kit.ts";

const plain = sample("main-plain");
const flat = sample("main-energy-flat");
const total = frames(plain);

const LEFT = -4.6;
const RIGHT = 6.4;
const energyBox: Box = { left: LEFT, right: RIGHT, bottom: 0.65, top: 3.05 };
const voiceBox: Box = { left: LEFT, right: RIGHT, bottom: 0.05, top: 0.35 };
const waveBox: Box = { left: LEFT, right: RIGHT, bottom: -1.95, top: -0.45 };
const flatWaveBox: Box = { left: LEFT, right: RIGHT, bottom: -3.85, top: -2.35 };

const middle = (box: Box): number => (box.top + box.bottom) / 2;
const middleLine = (box: Box): m.Mobject =>
  m.Line([box.left, middle(box)], [box.right, middle(box)]).setStroke(FAINT, { width: 2, opacity: 1 });

/** A label at the quiet right end of a plot (the sentence ends in silence there). */
const label = (text: string, box: Box, y: number): m.Mobject =>
  m.Text(text, { fontSize: 24, color: INK }).moveTo([box.right - 0.9, y]);

/** A cue that runs from `from` left to the gutter at `x`, down to `y`, then right into the new row at `LEFT`. */
const feed = (from: m.Point, x: number, y: number, color: m.Color): m.Mobject[] => {
  const stroke = { width: 4, opacity: 1 };
  return [
    m.VGroup(m.Line(from, [x, from[1]]).setStroke(color, stroke), m.Line([x, from[1]], [x, y]).setStroke(color, stroke)),
    m.Arrow([x, y], [LEFT - 0.05, y], { buff: 0 }).setStroke(color, stroke).setFill(color, { opacity: 1 }),
  ];
};

const zeros = plain.peak.map(() => 0);

const ZERO_X = -2.6;
const PER_UNIT = 14;
const ROW_Y = [1.3, 0.1, -1.1];
const BAR_HEIGHT = 0.7;

export default defineChapter({
  heading: "Energy",
  metaphor: "a loudness line that is pressed flat.",
  rows: () => {
    const energyLabel = label("energy", energyBox, energyBox.top - 0.2);
    const plainEnergy = energyCurve(plain.energy, energyBox, total);
    const waveLine = middleLine(waveBox);
    const waveLabel = label("wave", waveBox, waveBox.top - 0.2);
    const plainWave = waveShape(zeros, waveBox, total);
    const voiced = voicingBar(plain.voiced, voiceBox, total);
    const voicedLabel = label("voicing", voiceBox, middle(voiceBox));
    const greyEnergy = energyCurve(plain.energy, energyBox, total, DIM);
    const flatEnergy = energyCurve(flat.energy, energyBox, total);
    const greyWave = waveShape(plain.peak, waveBox, total, DIM);
    const flatWaveLine = middleLine(flatWaveBox);
    const flatWave = waveShape(zeros, flatWaveBox, total);
    const flatLabel = label("flat energy", flatWaveBox, flatWaveBox.top - 0.2);
    const firstEnergy: m.Point = [frameX(energyBox, total, 0.5), energyY(energyBox, plain.energy[0]!)];
    const firstVoiced = plain.voiced.indexOf(1);
    const energyFeed = feed(firstEnergy, -5.5, middle(flatWaveBox) - 0.3, ENERGY);
    const voiceFeed = feed([frameX(voiceBox, total, firstVoiced + 0.5), middle(voiceBox)], -5.05, middle(flatWaveBox) + 0.3, VOICE);

    const behindWave = waveShape(plain.peak, flatWaveBox, total, DIM);
    const outlineWave = waveShape(plain.peak, flatWaveBox, total, DIM).setFill(DIM, { opacity: 0.08 });
    const cue = m.Line([LEFT, energyBox.top + 0.05], [LEFT, waveBox.bottom]).setStroke(INK, { width: 2, opacity: 0.7 });

    const edits = [
      { sample: "main-energy-flat", name: "flat energy", color: ENERGY },
      { sample: "main-pitch-flat", name: "flat pitch", color: PITCH },
      { sample: "main-voicing-all", name: "all voiced", color: VOICE },
    ] as const;
    const value = (i: number): number => distanceOf(edits[i]!.sample);
    const names = edits.map((edit, i) => {
      const t = m.Text(edit.name, { fontSize: 28, color: INK });
      return t.moveTo([ZERO_X - 0.35 - t.width / 2, ROW_Y[i]!]);
    });
    const bars = edits.map((edit, i) =>
      m
        .Rectangle({ width: value(i) * PER_UNIT, height: BAR_HEIGHT })
        .setStroke(edit.color, { width: 0 })
        .setFill(edit.color, { opacity: 0.85 })
        .moveTo([ZERO_X + (value(i) * PER_UNIT) / 2, ROW_Y[i]!]),
    );
    const numbers = edits.map((_, i) => {
      const t = m.Text(value(i).toFixed(2), { fontSize: 28, color: INK });
      return t.moveTo([ZERO_X + value(i) * PER_UNIT + 0.2 + t.width / 2, ROW_Y[i]!]);
    });
    const zeroMark = m.Rectangle({ width: 0.06, height: 3.2 }).setStroke(DIM, { width: 0 }).setFill(DIM, { opacity: 1 }).moveTo([ZERO_X, 0.1]);
    const barAxis = m.Line([ZERO_X, -2.0], [ZERO_X + 0.6 * PER_UNIT + 0.5, -2.0]).setStroke(DIM, { width: 2, opacity: 1 });
    const axisName = m.Text("mel distance", { fontSize: 28, color: INK }).moveTo([ZERO_X + 0.6 * PER_UNIT - 1.6, -2.45]);

    return [
      paragraph`The same prosody head that predicts pitch and voicing also gives each frame one number for energy, its third output.`({
        sources: ["01-how-speech-is-made/notes.md", "../src/aula_voice/model.py", "../src/aula_voice/samples.py"],
      }),
      say`The same prosody head's third output is energy: one number for each frame, how loud the frame is, on a log scale.`,
      show`A baseline and the word energy appear. The blue energy curve of the plain sample is drawn from left to right and keeps its place.``100%`((s) => {
        s.add(baseline(energyBox));
        s.play(m.FadeIn(energyLabel), { runTime: 0.5 });
        s.play(m.Create(plainEnergy, { rateFunc: m.linear }), { runTime: 3 });
      }),

      paragraph`The energy curve and the largest value of the wave in each frame mostly go up and down together, and both fall low at the end.`({
        sources: ["01-how-speech-is-made/notes.md", "01-how-speech-is-made/curves.json"],
      }),
      say`Under it is the wave, the sound that comes out.`,
      show`A thin middle line grows under the energy plot, on the same time axis, with the word wave. The green wave of the plain sample opens from it, left to right, mirrored around the line.``100%`((s) => {
        s.add(waveLabel);
        s.play(m.Create(waveLine), { runTime: 0.5 });
        s.add(plainWave);
        s.play(m.Transform(plainWave, waveShape(plain.peak, waveBox, total)), { runTime: 2 });
      }),
      say`Its height is the largest value of the wave in each frame.`,
      say`The two mostly go up and down together. At the end, the blue line falls low, and the green shape shrinks to a line.`,
      show`A thin white line runs from left to right across the energy plot and the wave, on the same time axis, and leaves at the right end.``100%`((s) => {
        s.add(cue);
        s.play(m.ApplyMethod(cue.shift, [RIGHT - LEFT, 0, 0]), { runTime: 5, rateFunc: m.linear });
        s.play(m.FadeOut(cue), { runTime: 0.5 });
      }),
      say`Here is the plain sample.`,
      embed`the file main-plain.wav, the plain sample, 2.7 seconds, over the held energy curve and wave of the plain sample`("samples/main-plain.wav"),

      paragraph`One edit overrides only the predicted energy before the head: every voiced frame uses one energy. The head makes a new wave from the same pitch and voicing and the new energy. The wave is mostly lower where the energy was above the median and mostly taller where it was below, and the unvoiced frames change much less.`({
        sources: ["01-how-speech-is-made/notes.md", "../src/aula_voice/samples.py", "01-how-speech-is-made/curves.json"],
      }),
      say`Now one change, again an override before the head. Take the voiced frames.`,
      show`A teal voicing bar grows from the left under the energy plot, one bar for each voiced stretch.``50%`((s) => {
        s.add(voicedLabel);
        s.play(m.LaggedStart(...[...voiced].map((piece) => m.GrowFromEdge(piece, m.LEFT)), { lagRatio: 0.3 }), { runTime: 2 });
      }),
      say`Give them all one energy, the median, the middle value. The other frames keep theirs.`,
      show`The blue energy curve turns grey and stays as the plain curve. A new blue curve forms from it: in each teal stretch it moves to one level, and everywhere else it follows the grey curve.``75%`((s) => {
        s.add(greyEnergy);
        s.bringToBack(greyEnergy);
        s.play(m.Transform(plainEnergy, flatEnergy), { runTime: 2.5 });
      }),
      say`The head makes a new wave from the same pitch and voicing and the new energy.`,
      show`The green wave turns grey. Two cues run into a new row under the grey wave and end in arrows at the left edge of the row: a blue one from the new blue curve and a teal one from the voicing bar. The pitch is the same as before and is not redrawn. The wave of the edited sample opens in green in the new row, left to right, on the same time axis.``100%`((s) => {
        s.add(flatLabel, flatWaveLine);
        s.play(m.Transform(plainWave, greyWave), m.Create(energyFeed[0]!), m.Create(voiceFeed[0]!), { runTime: 1.5 });
        s.play(m.GrowArrow(energyFeed[1]!), m.GrowArrow(voiceFeed[1]!), { runTime: 0.5 });
        s.add(flatWave);
        s.play(m.Transform(flatWave, waveShape(flat.peak, flatWaveBox, total)), { runTime: 2 });
      }),
      say`Here is the sample with flat energy.`,
      embed`the file main-energy-flat.wav, the plain sample with the energy of the voiced frames set to the median, 2.7 seconds, over the held new wave in the new row`("samples/main-energy-flat.wav"),
      say`In the voiced frames, where the energy was above the median, the wave is mostly lower.`,
      show`In the new row, the grey plain wave fades in behind the green wave of the edited sample, on the same axis.``50%`((s) => {
        s.add(behindWave);
        s.bringToBack(behindWave);
        s.play(m.FadeIn(behindWave), { runTime: 1 });
      }),
      say`Where it was below, the wave is mostly taller. The frames that are not voiced change much less.`,
      show`The grey wave behind loses its fill and keeps only its outline, so that the green wave can be seen above or below it.``50%`((s) => {
        s.play(m.Transform(behindWave, outlineWave), { runTime: 1 });
      }),

      paragraph`The distance from the plain sample is larger for the flat energy edit than for the flat pitch and the voiced-everywhere edits, in this sentence.`({
        sources: ["01-how-speech-is-made/notes.md", "../src/aula_voice/samples.py", "01-how-speech-is-made/curves.json"],
      }),
      say`Here is the ${pronounce("mel", { say: "mell" })} distance again, a gap between spectrograms and not between sounds, for three edits of this sentence.`,
      show`The plots leave. A faint mark at zero, a baseline and the words mel distance appear. Three bars grow to the right from the mark, one in each row, to the real length of their distance: a blue bar for flat energy, an amber bar for flat pitch and a teal bar for all frames voiced. Each row has its name at the left and its number at the end of its bar.``75%`((s) => {
        s.fadeAll();
        s.add(zeroMark, barAxis);
        s.play(m.FadeIn(axisName, ...names), ...bars.map((b) => m.GrowFromEdge(b, m.LEFT)), { runTime: 2 });
        s.play(m.FadeIn(...numbers), { runTime: 0.5 });
      }),
      say`Flat energy is zero point three zero. Flat pitch has zero point four six, and all frames voiced has zero point one zero.`,
    ];
  },
});

function distanceOf(name: Parameters<typeof sample>[0]): number {
  const distance = sample(name).mel_distance;
  if (distance === undefined) throw new Error(`${name} has no mel_distance`);
  return distance;
}
