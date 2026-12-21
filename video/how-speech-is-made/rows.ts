import { m } from "@beff/aula";

import { type Box, DIM, ENERGY, PITCH, rowLabel, VOICING, WAVE } from "../shared/look.ts";
import { energyCurve, pitchCurve, plain, type Sample, strip, voicingBar, wave, xAt } from "../shared/speech.ts";

/** The rows of the video, on one time axis. Each chapter puts the same thing in the same row. */
export const ROWS = {
  pitch: { left: -4.9, right: 6.5, bottom: 1.35, top: 2.9 },
  voicing: { left: -4.9, right: 6.5, bottom: 0.72, top: 0.92 },
  energy: { left: -4.9, right: 6.5, bottom: -0.65, top: 0.4 },
  strip: { left: -4.9, right: 6.5, bottom: -1.75, top: -1.15 },
} satisfies Record<string, Box>;

/** The pitch row: the pitch of the sentence fills it. */
export const NEAR = { low: 130, high: 260 };
/** The pitch row with room for the sentence one octave higher. */
export const WIDE = { low: 130, high: 520 };

export const names = () => ({
  pitch: rowLabel("pitch", ROWS.pitch, PITCH),
  voicing: rowLabel("voicing", ROWS.voicing, VOICING),
  energy: rowLabel("energy", ROWS.energy, ENERGY),
  strip: rowLabel("tokens", ROWS.strip, DIM),
  wave: rowLabel("wave", ROWS.strip, WAVE),
});

export const pitchOf = (sample: Sample, range: { low: number; high: number }, color: string = PITCH) =>
  pitchCurve(sample.hz, ROWS.pitch, { ...range, color });

/** The three curves of a sample in their rows. */
export const curvesOf = (sample: Sample) => ({
  pitch: pitchOf(sample, NEAR),
  voicing: voicingBar(sample, ROWS.voicing),
  energy: energyCurve(sample, ROWS.energy),
});

export const stripRow = (sample: Sample = plain) => strip(sample.tokens, ROWS.strip);
export const waveRow = (sample: Sample) => wave(sample.peak, ROWS.strip);

/** A grey band over a stretch of frames, through the rows from `bottom` to `top`. */
export function band(start: number, frames: number, bottom: number, top: number) {
  const left = xAt(ROWS.strip, start);
  const width = xAt(ROWS.strip, start + frames) - left;
  const rect = m.Rectangle({ width, height: top - bottom, strokeWidth: 0, color: DIM });
  return rect.setFill(DIM, { opacity: 0.25 }).moveTo([left + width / 2, (bottom + top) / 2]);
}
