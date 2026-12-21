import { m } from "@beff/aula";

import { type Box, DIM, midY, TOKEN, WAVE } from "../shared/look.ts";
import body from "./body.json" with { type: "json" };

/** The tokens of "bread" in the sentence: 22 to 26. */
const FIRST = 22;
export const COUNT = 5;
const own = <T>(rows: readonly T[]): T[] => rows.slice(FIRST, FIRST + COUNT);

export const symbols = own(body.symbols).map((symbol) => symbol ?? "");
export const rawLengths = own(body.duration_raw);
export const lengths = own(body.durations);
export const FRAMES = lengths.reduce((sum, n) => sum + n, 0);
/** The index of the token that each frame belongs to. */
export const owner = lengths.flatMap((n, i) => Array.from({ length: n }, () => i));

const values = {
  token: own(body.token),
  voice: body.voice,
  state: own(body.state),
  frame: (() => {
    const start = body.durations.slice(0, FIRST).reduce((sum, n) => sum + n, 0);
    return body.body.slice(start, start + FRAMES);
  })(),
};
export const tokenValues = values.token;
export const voiceValues = values.voice;
export const summed = values.token.map((row) => row.map((v, i) => v + (values.voice[i] ?? 0)));
export const stateValues = values.state;
export const frameValues = values.frame;

/** The weights of the stress mark of "bread" on every token, in the third block of the text encoder. */
export const STRESS = 24;
export const stressWeights = body.attention[2]?.[STRESS] ?? [];

/** The left edge and the width of column `i` of `count`. */
export function slot(box: Box, i: number, count: number) {
  const width = (box.right - box.left) / count;
  return { x: box.left + (i + 0.5) * width, width };
}

/** Each row of `rows` as a column of cells. A brighter cell is a larger value. All cells share one scale. */
export function columns(rows: readonly (readonly number[])[], box: Box, color: string = TOKEN) {
  const largest = Math.max(...rows.flat().map(Math.abs));
  return m.VGroup(
    ...rows.map((row, i) => {
      const { x, width } = slot(box, i, rows.length);
      const height = (box.top - box.bottom) / row.length;
      const cells = row.map((value, k) => {
        const cell = m.Rectangle({ width: width * 0.86, height: height * 0.86, strokeWidth: 0, color });
        const share = Math.abs(value) / largest;
        return cell.setFill(color, { opacity: 0.1 + 0.85 * share }).moveTo([x, box.top - (k + 0.5) * height]);
      });
      return m.VGroup(...cells);
    }),
  );
}

/** Three dots under each column: the list goes on. */
export const dots = (count: number, box: Box) =>
  m.VGroup(
    ...Array.from({ length: count }, (_, i) => {
      const { x } = slot(box, i, count);
      return m.VGroup(...[0, 1, 2].map((k) => m.Dot([x, box.bottom - 0.12 - k * 0.12], { radius: 0.03, color: DIM })));
    }),
  );

/** The tokens of "bread" as tiles with their symbols, one over each column of `box`. */
export function tiles(box: Box) {
  return m.VGroup(
    ...symbols.map((symbol, i) => {
      const { x, width } = slot(box, i, COUNT);
      const rect = m.Rectangle({ width: width * 0.86, height: box.top - box.bottom, color: TOKEN, strokeWidth: 3 });
      rect.setFill(TOKEN, { opacity: 0.25 });
      return m.VGroup(rect, m.Text(symbol, { fontSize: 48 })).moveTo([x, midY(box)]);
    }),
  );
}

/** An arc over a row at height `y`, from `from` to `to`. A larger weight gives a thicker and brighter arc. */
export function arc(from: number, to: number, y: number, share: number, color: string = TOKEN) {
  const turn = from < to ? -1.5 : 1.5;
  const line = m.ArcBetweenPoints([from, y], [to, y], { angle: turn, color });
  return line.setStroke(color, { width: 1.5 + 7 * share, opacity: 0.15 + 0.85 * share });
}

export const TILE_ROW: Box = { left: -4, right: 4, bottom: 1.95, top: 2.75 };
export const COLUMN_ROW: Box = { left: -4, right: 4, bottom: -1.35, top: 1.65 };
export const FRAME_COLOR = WAVE;
