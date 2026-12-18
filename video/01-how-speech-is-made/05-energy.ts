import { AulaChapter, embed, m, say, show } from "@beff/aula";

import {
  DIM,
  ENERGY,
  FAINT,
  INK,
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
import mainEnergyFlatWav from "./samples/main-energy-flat.wav";
import mainPlainWav from "./samples/main-plain.wav";

const plain = sample("main-plain");
const flat = sample("main-energy-flat");
const total = frames(plain);

const LEFT = -4.6;
const RIGHT = 6.4;
const energyBox: Box = { left: LEFT, right: RIGHT, bottom: 1.95, top: 3.0 };
const voiceBox: Box = { left: LEFT, right: RIGHT, bottom: 1.4, top: 1.65 };
const waveBox: Box = { left: LEFT, right: RIGHT, bottom: 0.0, top: 0.9 };
const flatWaveBox: Box = { left: LEFT, right: RIGHT, bottom: -1.35, top: -0.4 };

const middle = (box: Box): number => (box.top + box.bottom) / 2;
const middleLine = (box: Box): m.Mobject =>
  m.Line([box.left, middle(box)], [box.right, middle(box)]).setStroke(FAINT, { width: 2, opacity: 1 });

/** A label at the quiet right end of a plot (the sentence ends in silence there). */
const label = (text: string, box: Box, y: number): m.Mobject => {
  const t = m.Text(text, { fontSize: 28, color: INK });
  return t.moveTo([box.right - t.width / 2, y]);
};

/** A cue that runs from `from` left to the gutter at `x`, down to `y`, then right into the new row at `LEFT`. */
const feed = (from: m.Point, x: number, y: number, color: m.Color): m.Mobject[] => {
  const stroke = { width: 4, opacity: 1 };
  return [
    m.VGroup(m.Line(from, [x, from[1]]).setStroke(color, stroke), m.Line([x, from[1]], [x, y]).setStroke(color, stroke)),
    m.Arrow([x, y], [LEFT - 0.05, y], { buff: 0 }).setStroke(color, stroke).setFill(color, { opacity: 1 }),
  ];
};

const zeros = plain.peak.map(() => 0);

export default AulaChapter({
  id: "energy",
  heading: say`Energy`,
  metaphor: "a loudness line that is pressed flat.",
  camera: "off",
  timeline: () => {
    const energyLabel = label("energy", energyBox, energyBox.top - 0.2);
    const plainEnergy = energyCurve(plain.energy, energyBox, total);
    const waveLine = middleLine(waveBox);
    const waveLabel = label("wave", waveBox, waveBox.top + 0.18);
    const plainWave = waveShape(zeros, waveBox, total);
    const voiced = voicingBar(plain.voiced, voiceBox, total);
    const voicedLabel = label("voicing", voiceBox, middle(voiceBox));
    const greyEnergy = energyCurve(plain.energy, energyBox, total, DIM);
    const flatEnergy = energyCurve(flat.energy, energyBox, total);
    const greyWave = waveShape(plain.peak, waveBox, total, DIM);
    const flatWaveLine = middleLine(flatWaveBox);
    const flatWave = waveShape(zeros, flatWaveBox, total);
    // Sit above the wave fill so text does not cross the painted wave shape.
    const flatLabel = label("wave · flat energy", flatWaveBox, flatWaveBox.top + 0.2);
    const firstEnergy: m.Point = [frameX(energyBox, total, 0.5), energyY(energyBox, plain.energy[0]!)];
    const firstVoiced = plain.voiced.indexOf(1);
    const energyFeed = feed(firstEnergy, -5.5, middle(flatWaveBox) - 0.3, ENERGY);
    const voiceFeed = feed([frameX(voiceBox, total, firstVoiced + 0.5), middle(voiceBox)], -5.05, middle(flatWaveBox) + 0.3, VOICE);

    const behindWave = waveShape(plain.peak, flatWaveBox, total, DIM);
    const outlineWave = waveShape(plain.peak, flatWaveBox, total, DIM).setFill(DIM, { opacity: 0.08 });
    const cue = m.Line([LEFT, energyBox.top + 0.05], [LEFT, waveBox.bottom]).setStroke(INK, { width: 2, opacity: 0.7 });

    // Longest voiced stretch above / below the median energy (from curves.json).
    const aboveRun: [number, number] = [76, 87];
    const belowRun: [number, number] = [141, 149];
    const bracket = (run: [number, number], color: m.Color, tag: string, tagY: number) => {
      const x0 = frameX(flatWaveBox, total, run[0]);
      const x1 = frameX(flatWaveBox, total, run[1]);
      const y0 = flatWaveBox.bottom;
      const y1 = flatWaveBox.top;
      const frame = m
        .Rectangle({ width: Math.max(x1 - x0, 0.35), height: y1 - y0 })
        .setStroke(color, { width: 2.5, opacity: 1 })
        .setFill(color, { opacity: 0.12 })
        .moveTo([(x0 + x1) / 2, (y0 + y1) / 2]);
      const name = m.Text(tag, { fontSize: 28, color }).moveTo([(x0 + x1) / 2, tagY]);
      return m.VGroup(frame, name);
    };
    // Tags sit inside the frame, above the wave row (not below the dock).
    const aboveMark = bracket(aboveRun, ENERGY, "was louder", flatWaveBox.bottom - 0.33);
    const belowMark = bracket(belowRun, WAVE, "was quieter", flatWaveBox.bottom - 0.33);

    return [
      paragraph`The same model that predicts pitch and voicing also gives each frame one number for energy: how loud the frame is.`({
        sources: ["01-how-speech-is-made/notes.md", "../src/aula_voice/model.py", "../src/aula_voice/samples.py"],
      }),
      say`Energy is how loud each frame is.`,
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
      say`The two mostly go up and down together.`,
      show`A thin white line runs from left to right across the energy plot and the wave, on the same time axis, and leaves at the right end.``100%`((s) => {
        s.add(cue);
        s.play(m.ApplyMethod(cue.shift, [RIGHT - LEFT, 0, 0]), { runTime: 5, rateFunc: m.linear });
        s.play(m.FadeOut(cue), { runTime: 0.5 });
      }),
      say`Here is the plain sample.`,
      embed`the file main-plain.wav, the plain sample, 2.7 seconds, over the held energy curve and wave of the plain sample`(mainPlainWav),

      paragraph`One edit overrides only the predicted energy before the head: every voiced frame uses one energy.`({
        sources: ["01-how-speech-is-made/notes.md", "../src/aula_voice/samples.py", "01-how-speech-is-made/curves.json"],
      }),
      say`Now we make one change, again as an override before the head. Take the voiced frames.`,
      show`A teal voicing bar grows from the left under the energy plot, one bar for each voiced stretch.``50%`((s) => {
        s.add(voicedLabel);
        s.play(m.LaggedStart(...[...voiced].map((piece) => m.GrowFromEdge(piece, m.LEFT)), { lagRatio: 0.3 }), { runTime: 2 });
      }),
      say`Give them all one energy, the middle value. The other frames keep theirs.`,
      show`The blue energy curve turns grey and stays as the plain curve. A new blue curve forms from it: in each teal stretch it moves to one level, and everywhere else it follows the grey curve.``75%`((s) => {
        s.add(greyEnergy);
        s.bringToBack(greyEnergy);
        s.play(m.Transform(plainEnergy, flatEnergy), { runTime: 2.5 });
      }),

      paragraph`The head makes a new wave from the same pitch and voicing and the new energy.`({
        sources: ["01-how-speech-is-made/notes.md", "../src/aula_voice/samples.py", "01-how-speech-is-made/curves.json"],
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
      embed`the file main-energy-flat.wav, the plain sample with the energy of the voiced frames set to the median, 2.7 seconds, over the held new wave in the new row`(mainEnergyFlatWav),

      paragraph`Where the energy was above the middle value the new wave is mostly lower, and where it was below the new wave is mostly taller.`({
        sources: ["01-how-speech-is-made/notes.md", "../src/aula_voice/samples.py", "01-how-speech-is-made/curves.json"],
      }),
      say`Where the energy was above that middle value, the wave is mostly lower.`,
      show`In the new row, the grey plain wave fades in behind the green wave. A blue bracket marks a stretch that was louder on the plain energy.``60%`((s) => {
        s.add(behindWave);
        s.bringToBack(behindWave);
        s.play(m.FadeIn(behindWave), { runTime: 1 });
        s.play(m.FadeIn(aboveMark));
      }),
      say`Where it was below, the wave is mostly taller.`,
      show`The grey wave behind loses its fill. A green bracket marks a stretch that was quieter on the plain energy.``60%`((s) => {
        s.play(m.Transform(behindWave, outlineWave), { runTime: 1 });
        s.play(m.FadeIn(belowMark));
      }),
    ];
  },
});
