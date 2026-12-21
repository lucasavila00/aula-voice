import { m } from "@beff/aula";

import { type Box, ENERGY, PITCH, rowLabel, VOICING } from "../shared/look.ts";
import { curve, pitchCurve, plain, type Sample, voicingBar, waveBars } from "../shared/speech.ts";
import { FRAMES } from "./columns.ts";

/** The row of the twenty frames of "bread", with room for the curves under it. */
export const LINE: Box = { left: -4.6, right: 6.4, bottom: 0.2, top: 1.7 };
const PITCH_ROW: Box = { left: -4.6, right: 6.4, bottom: -0.75, top: -0.1 };
const VOICING_ROW: Box = { left: -4.6, right: 6.4, bottom: -1.2, top: -1.05 };
const ENERGY_ROW: Box = { left: -4.6, right: 6.4, bottom: -1.95, top: -1.45 };
/** The first frame of "bread" in the curves of the sentence. */
const START = 68;
const cut = <T>(values: readonly T[]) => values.slice(START, START + FRAMES);
const word: Sample = { ...plain, hz: cut(plain.hz), voiced: cut(plain.voiced), energy: cut(plain.energy) };

/** The names of the three rows, and the three curves of "bread" under the frames of `LINE`. */
export const wordCurves = () => ({
  names: m.VGroup(
    rowLabel("pitch", PITCH_ROW, PITCH),
    rowLabel("voicing", VOICING_ROW, VOICING),
    rowLabel("energy", { ...ENERGY_ROW, bottom: -1.75, top: -1.65 }, ENERGY),
  ),
  pitch: pitchCurve(word.hz, PITCH_ROW, { low: 140, high: 225, total: FRAMES }),
  voicing: voicingBar(word, VOICING_ROW, FRAMES),
  energy: curve(word.energy, ENERGY_ROW, { low: -2, high: 1.4, color: ENERGY, total: FRAMES }),
});

/** The wave of "bread", one bar for each frame. */
export const soundBars = (box: Box) => waveBars(cut(plain.peak), box);
