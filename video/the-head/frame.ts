import { m } from "@beff/aula";

import { type Box, midY, TOKEN, WAVE } from "../shared/look.ts";
import { wave, xAt } from "../shared/speech.ts";
import head from "./head.json" with { type: "json" };

export { head };
export const FRAME = head.frames.vowel;
export const HZ = head.source.f0;
/** The frames that the clips have, and that the pictures of the whole sentence show. */
const [FIRST, LAST] = [17, 159];
export const SPAN = LAST - FIRST;

/** The wave of the whole sentence. */
export const sentenceWave = (box: Box, peaks: readonly number[] = head.curves.peak, color: string = WAVE) =>
  wave(peaks.slice(FIRST, LAST), box, color, SPAN);
export const frameX = (box: Box, frame: number) => xAt(box, frame - FIRST, SPAN);

/** The bins that the pictures show: 0 to 5 kHz, where the source has its harmonics. */
const BINS = 126;
export const binX = (box: Box, bin: number) => xAt(box, bin + 0.5, BINS);

/** One bar for each bin. The height is the strength in decibels: the top of the box is `top`, its bottom is 50 dB lower. */
export function bins(magnitude: readonly number[], box: Box, color: string = WAVE) {
  const largest = Math.max(...magnitude);
  const width = ((box.right - box.left) / BINS) * 0.75;
  return m.VGroup(
    ...magnitude.slice(0, BINS).map((value, bin) => {
      const share = Math.max(0, 1 + (20 * Math.log10(Math.max(value, 1e-9) / largest)) / 50);
      const height = Math.max(0.03, share * (box.top - box.bottom));
      const bar = m.Rectangle({ width, height, strokeWidth: 0, color });
      return bar.setFill(color, { opacity: 0.9 }).moveTo([binX(box, bin), box.bottom + height / 2]);
    }),
  );
}

/** Samples as a line. `peak` is the value at the top of the box. */
export function samples(values: readonly number[], box: Box, peak: number, color: string = WAVE) {
  const half = (box.top - box.bottom) / 2;
  const points = values.map((value, n): m.Point => [
    box.left + ((box.right - box.left) * (n + 0.5)) / values.length,
    midY(box) + (half * value) / peak,
  ]);
  return m.VMobject().setPointsAsCorners(points).setStroke(color, { width: 4 });
}

const SIZE = head.settings.window;
const vowel = head.output.vowel;
/** The angle that the head gives a bin of the vowel. Below 2.5 kHz it is the angle of the source plus the turn of the blocks. */
const angle = (bin: number) => {
  const turn = vowel.phase[bin] ?? 0;
  if (bin >= head.settings.output_band_first_bin) return turn;
  return turn + Math.atan2(head.source.feature_sin[bin] ?? 0, head.source.feature_cos[bin] ?? 1);
};
/** The 600 samples that the first `count` bins of the vowel make. */
const binWave = (bin: number) =>
  Array.from({ length: SIZE }, (_, n) => {
    const scale = bin === 0 || bin === SIZE / 2 ? 1 : 2;
    const magnitude = vowel.harmonic_magnitude[bin] ?? 0;
    return (scale * magnitude * Math.cos((2 * Math.PI * bin * n) / SIZE + angle(bin))) / SIZE;
  });
export const sumOfBins = (list: readonly number[]) => {
  const waves = list.map(binWave);
  return Array.from({ length: SIZE }, (_, n) => waves.reduce((sum, w) => sum + (w[n] ?? 0), 0));
};
export const ALL_BINS = Array.from({ length: head.settings.bins }, (_, bin) => bin);

/** A list of numbers as a grid of cells, `rows` high. A brighter cell is a larger value. The largest 5 % of the cells are all at full brightness. */
export function grid(values: readonly number[], center: m.Point, cell: number, rows: number, color: string = TOKEN) {
  const sorted = values.map(Math.abs).toSorted((a, b) => a - b);
  const largest = sorted[Math.floor(sorted.length * 0.95)] ?? 1;
  const cols = Math.ceil(values.length / rows);
  return m.VGroup(
    ...values.map((value, i) => {
      const x = (Math.floor(i / rows) - (cols - 1) / 2) * cell;
      const y = ((rows - 1) / 2 - (i % rows)) * cell;
      const square = m.Square({ sideLength: cell * 0.86, strokeWidth: 0, color });
      square.setFill(color, { opacity: 0.1 + 0.85 * Math.min(1, Math.abs(value) / largest) });
      return square.moveTo([center[0] + x, center[1] + y]);
    }),
  );
}
