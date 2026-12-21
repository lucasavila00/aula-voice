import { m } from "@beff/aula";

import curves from "./curves.json" with { type: "json" };
import { type Box, DIM, ENERGY, FAINT, midY, PITCH, TOKEN, VOICING, WAVE } from "./look.ts";

/** One token of a sentence: its symbol (null for the blank token at an end), its first frame and its length in frames. */
export interface Token {
  symbol: string | null;
  start: number;
  frames: number;
}

/** One sample of `curves.json`: real values of the released model (`python -m aula_voice.samples`). One value for each frame of 12.5 ms. */
export interface Sample {
  tokens: Token[];
  hz: (number | null)[];
  voiced: number[];
  energy: number[];
  peak: number[];
}

export const plain: Sample = curves["main-plain"];
export const equalLengths: Sample = curves["main-durations-equal"];
export const flatPitch: Sample = curves["main-pitch-flat"];
export const octaveUp: Sample = curves["main-pitch-octave-up"];
export const student: Sample = curves["teacher-student"];
export const kokoro = curves["teacher-kokoro"];

export const SENTENCE = "She keeps the fresh bread on the top shelf.";
/** The frames that the pictures of `SENTENCE` show. After them the wave is silent. */
export const VIEW = 165;

/** The place of a frame on the time axis of a box. */
export const xAt = (box: Box, frame: number, total: number = VIEW): number =>
  box.left + ((box.right - box.left) * frame) / total;

const tile = (left: number, right: number, box: Box, color: string) => {
  const width = Math.max(0.02, right - left - 0.03);
  const rect = m.Rectangle({ width, height: box.top - box.bottom, color, strokeWidth: 2 });
  return rect.setFill(color, { opacity: 0.25 }).moveTo([(left + right) / 2, midY(box)]);
};

/** The tokens as tiles on the time axis: each tile is as wide as its length. The blank tokens are grey. */
export function strip(tokens: readonly Token[], box: Box, total: number = VIEW) {
  return m.VGroup(
    ...tokens
      .filter((t) => t.start < total)
      .map((t) =>
        tile(
          xAt(box, t.start, total),
          xAt(box, Math.min(total, t.start + t.frames), total),
          box,
          t.symbol === null ? DIM : TOKEN,
        ),
      ),
  );
}

/** The same tokens as tiles of one width: the tokens before they have a length. */
export function evenStrip(tokens: readonly Token[], box: Box) {
  return strip(
    tokens.map((t, i) => ({ symbol: t.symbol, start: i, frames: 1 })),
    box,
    tokens.length,
  );
}

interface CurveStyle {
  low: number;
  high: number;
  color: string;
  total?: number;
  width?: number;
}

/** One value for each frame as a line, with a gap where the value is null. */
export function curve(values: readonly (number | null)[], box: Box, style: CurveStyle) {
  const { low, high, color, total = VIEW, width = 5 } = style;
  const runs: m.Point[][] = [];
  let run: m.Point[] = [];
  values.slice(0, total).forEach((value, frame) => {
    if (value === null) {
      if (run.length > 1) runs.push(run);
      run = [];
      return;
    }
    const share = Math.min(1, Math.max(0, (value - low) / (high - low)));
    run.push([xAt(box, frame + 0.5, total), box.bottom + (box.top - box.bottom) * share]);
  });
  if (run.length > 1) runs.push(run);
  return m.VGroup(...runs.map((points) => m.VMobject().setPointsAsCorners(points).setStroke(color, { width })));
}

const octaves = (hz: number | null) => (hz === null ? null : Math.log2(hz / 100));

/** The pitch in Hz on an axis in octaves, so equal steps are equal ratios. */
export const pitchCurve = (
  hz: readonly (number | null)[],
  box: Box,
  style: { low: number; high: number; color?: string; total?: number; width?: number },
) =>
  curve(hz.map(octaves), box, {
    ...style,
    color: style.color ?? PITCH,
    low: Math.log2(style.low / 100),
    high: Math.log2(style.high / 100),
  });

/** The height of a pitch in the box of `pitchCurve`. */
export const pitchY = (hz: number, box: Box, low: number, high: number): number =>
  box.bottom + ((box.top - box.bottom) * Math.log2(hz / low)) / Math.log2(high / low);

export const energyCurve = (sample: Sample, box: Box) =>
  curve(sample.energy, box, { low: -2, high: 1.5, color: ENERGY });

/** A bar under each stretch of voiced frames. */
export function voicingBar(sample: Sample, box: Box, total: number = VIEW) {
  const bars: m.Mobject[] = [];
  let start = -1;
  for (let frame = 0; frame <= total; frame += 1) {
    const on = frame < total && sample.voiced[frame] === 1;
    if (on && start < 0) start = frame;
    if (!on && start >= 0) {
      const left = xAt(box, start, total);
      const right = xAt(box, frame, total);
      const bar = m.Rectangle({ width: right - left, height: box.top - box.bottom, strokeWidth: 0, color: VOICING });
      bars.push(bar.setFill(VOICING, { opacity: 0.85 }).moveTo([(left + right) / 2, midY(box)]));
      start = -1;
    }
  }
  return m.VGroup(...bars);
}

/** The outline of the wave: the largest value of each frame, up and down from the middle of the box. */
export function wave(peaks: readonly number[], box: Box, color: string = WAVE, total: number = VIEW) {
  const half = (box.top - box.bottom) / 2 / 0.72;
  const shown = peaks.slice(0, total);
  const side = (sign: number) =>
    shown.map((peak, frame): m.Point => [xAt(box, frame + 0.5, total), midY(box) + sign * (0.015 + peak * half)]);
  return m.Polygon(...side(1), ...side(-1).toReversed(), { color, strokeWidth: 1 }).setFill(color, { opacity: 0.85 });
}

/** A thin line that marks the bottom of a row. */
export const baseline = (box: Box) => m.Line([box.left, box.bottom], [box.right, box.bottom], { color: FAINT, strokeWidth: 2 });
