import { defineChapter, m, say, show } from "@beff/aula";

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

/** An elbow of an arrow: from `from` left to the gutter at `x`, then down to `bottom`. */
const feed = (from: m.Point, x: number, bottom: number, color: m.Color): m.Mobject =>
  m.VGroup(
    m.Line(from, [x, from[1]]).setStroke(color, { width: 4, opacity: 1 }),
    m.Arrow([x, from[1]], [x, bottom], { buff: 0 }).setStroke(color, { width: 4, opacity: 1 }).setFill(color, { opacity: 1 }),
  );

const zeros = plain.peak.map(() => 0);

const BAR_BASE = -3.0;
const BAR_SCALE = 5.5;
const bar = (x: number, distance: number, color: m.Color): m.Mobject =>
  m
    .Rectangle({ width: 1.8, height: distance * BAR_SCALE })
    .setStroke(color, { width: 0 })
    .setFill(color, { opacity: 0.85 })
    .moveTo([x, BAR_BASE + (distance * BAR_SCALE) / 2]);
const barText = (text: string, x: number, y: number): m.Mobject => m.Text(text, { fontSize: 24, color: INK }).moveTo([x, y]);

export default defineChapter({
  heading: "Energy",
  metaphor: "a loudness line that is pressed flat.",
  rows: () => {
    const energyLabel = label("energy", energyBox, energyBox.top - 0.2);
    const plainEnergy = energyCurve(plain.energy, energyBox, total);
    const waveLine = middleLine(waveBox);
    const waveLabel = label("wave", waveBox, waveBox.top + 0.0);
    const plainWave = waveShape(zeros, waveBox, total);
    const voiced = voicingBar(plain.voiced, voiceBox, total);
    const voicedLabel = label("voiced", voiceBox, middle(voiceBox));
    const greyEnergy = energyCurve(plain.energy, energyBox, total, DIM);
    const flatEnergy = energyCurve(flat.energy, energyBox, total);
    const greyWave = waveShape(plain.peak, waveBox, total, DIM);
    const flatWaveLine = middleLine(flatWaveBox);
    const flatWave = waveShape(zeros, flatWaveBox, total);
    const flatLabel = label("flat energy", flatWaveBox, flatWaveBox.top + 0.0);
    const firstEnergy: m.Point = [frameX(energyBox, total, 0.5), energyY(energyBox, plain.energy[0]!)];
    const firstVoiced = plain.voiced.indexOf(1);
    const energyFeed = feed(firstEnergy, -5.5, flatWaveBox.top + 0.1, ENERGY);
    const voiceFeed = feed([frameX(voiceBox, total, firstVoiced + 0.5), middle(voiceBox)], -5.05, flatWaveBox.top + 0.1, VOICE);

    const axis = m.Line([-4.3, BAR_BASE], [6.3, BAR_BASE]).setStroke(FAINT, { width: 2, opacity: 1 });
    const upright = m.Line([-4.3, BAR_BASE], [-4.3, BAR_BASE + 3.4]).setStroke(FAINT, { width: 2, opacity: 1 });
    const edits = [
      { sample: "main-energy-flat", name: "flat energy", color: ENERGY },
      { sample: "main-pitch-flat", name: "flat pitch", color: PITCH },
      { sample: "main-voicing-all", name: "all voiced", color: VOICE },
    ] as const;
    const xs = [-2.2, 0.9, 4.0];
    const bars = edits.map((edit, i) => bar(xs[i]!, distanceOf(edit.sample), edit.color));
    const names = edits.map((edit, i) => barText(edit.name, xs[i]!, BAR_BASE - 0.4));
    const numbers = edits.map((edit, i) =>
      barText(distanceOf(edit.sample).toFixed(2), xs[i]!, BAR_BASE + distanceOf(edit.sample) * BAR_SCALE + 0.35),
    );
    const distanceLabel = m.Text("distance", { fontSize: 24, color: INK }).rotate(m.PI / 2).moveTo([-4.8, BAR_BASE + 1.7]);

    return [
      paragraph`The model gives each frame one number, its energy.`({
        sources: ["how-speech-is-made/notes.md", "../src/aula_voice/model.py"],
      }),
      say`The third curve is energy: one number for each frame, how loud the frame is, on a log scale.`,
      show`A baseline and the word energy appear. The blue energy curve of the plain sample is drawn from left to right and keeps its place.``100%`((s) => {
        s.add(baseline(energyBox));
        s.play(m.FadeIn(energyLabel), { runTime: 0.5 });
        s.play(m.Create(plainEnergy, { rateFunc: m.linear }), { runTime: 3 });
      }),

      paragraph`The energy curve and the largest value of the wave in each frame mostly go up and down together, and both fall low at the end.`({
        sources: ["how-speech-is-made/notes.md", "how-speech-is-made/curves.json"],
      }),
      say`Under it is the wave, the sound that comes out.`,
      show`A thin middle line grows under the energy plot, on the same time axis, with the word wave. The green wave of the plain sample opens from it, left to right, mirrored around the line.``100%`((s) => {
        s.add(waveLabel);
        s.play(m.Create(waveLine), { runTime: 0.5 });
        s.add(plainWave);
        s.play(m.Transform(plainWave, waveShape(plain.peak, waveBox, total)), { runTime: 2 });
      }),
      say`Its height is the largest value of the wave in each frame. The two mostly go up and down together. At the end, the blue line falls low, and the green shape shrinks to a line.`,

      paragraph`One edit makes every voiced frame use one energy. The head makes a new wave from the same pitch and voicing and the new energy. The wave is mostly lower where the energy was above the median and mostly taller where it was below, and the unvoiced frames change much less.`({
        sources: ["how-speech-is-made/notes.md", "../src/aula_voice/samples.py", "how-speech-is-made/curves.json"],
      }),
      say`Now one change. Take the voiced frames.`,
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
      show`The green wave turns grey. Two arrows run into a new row under the grey wave: a blue one from the new blue curve and a teal one from the voicing bar. The pitch is the same as before and is not redrawn. The wave of the edited sample opens in green in the new row, left to right, on the same time axis.``100%`((s) => {
        s.add(flatLabel, flatWaveLine);
        s.play(m.Transform(plainWave, greyWave), m.GrowArrow(energyFeed[1]!), m.GrowArrow(voiceFeed[1]!), m.Create(energyFeed[0]!), m.Create(voiceFeed[0]!), { runTime: 1.5 });
        s.add(flatWave);
        s.play(m.Transform(flatWave, waveShape(flat.peak, flatWaveBox, total)), { runTime: 2 });
      }),
      say`In the voiced frames, where the energy was above the median, the wave is mostly lower. Where it was below, the wave is mostly taller. The frames that are not voiced change much less.`,

      paragraph`The distance from the plain sample is larger for the flat energy edit than for the flat pitch and the voiced-everywhere edits, in this sentence.`({
        sources: ["how-speech-is-made/notes.md", "../src/aula_voice/samples.py", "how-speech-is-made/curves.json"],
      }),
      say`Here is the same measure as before: the distance from the plain sample, for three edits of this sentence. It compares spectrograms, not the sound itself.`,
      show`The plots leave. A baseline and an upright line with the word distance appear, and three bars grow from the baseline together: a blue bar for flat energy, an amber bar for flat pitch and a teal bar for all frames voiced, each as high as its distance and each with its number.``75%`((s) => {
        s.fadeAll();
        s.add(axis, distanceLabel);
        s.play(...bars.map((b) => m.GrowFromEdge(b, m.DOWN)), m.FadeIn(...names), { runTime: 2 });
        s.play(m.FadeIn(...numbers), { runTime: 0.5 });
      }),
      say`Flat energy has the largest of the three, zero point five seven. Flat pitch has zero point three seven, and all frames voiced has zero point zero eight.`,
    ];
  },
});

function distanceOf(name: Parameters<typeof sample>[0]): number {
  const distance = sample(name).mel_distance;
  if (distance === undefined) throw new Error(`${name} has no mel_distance`);
  return distance;
}
