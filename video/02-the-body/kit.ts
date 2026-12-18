/** Kit for "The Body": schematic palette and helpers. No sample curves. */
import { m, type Lexicon } from "@beff/aula";
import { paragraph as methodParagraph } from "@beff/aula-method";

export const paragraph = methodParagraph;

/** The readings of the words of the video. Phonon reads text, so it says each `say`. */
const lexicon: Lexicon = {
  aula: { say: "ow la", phonemes: { aula: "ˈWlə" } },
  F0: { say: "F zero" },
  prosody: { say: "prosody" },
};

export const BG = "#11151B";
export const INK = "#EEEAE2";
export const DIM = "#949FAB";
export const FAINT = "#3C4651";
export const PITCH = "#EBB24C";
export const VOICE = "#52B69C";
export const ENERGY = "#5C8DDA";
export const TOKEN = "#AA8DE2";
export const WAVE = "#A8DB7D";

export const theme: m.ThemePart = {
  picture: { background: BG, heading: INK, accent: PITCH, docked: DIM },
  narration: { lexicon },
};

export type Box = { left: number; right: number; bottom: number; top: number };

export const label = (text: string, color: m.Color = INK, fontSize = 28): m.Mobject =>
  m.Text(text, { fontSize, color });

export const greyBox = (x: number, y: number, width: number, height: number, fill = 0.35): m.Mobject =>
  m
    .Rectangle({ width, height })
    .setStroke(DIM, { width: 2, opacity: 1 })
    .setFill(FAINT, { opacity: fill })
    .moveTo([x, y]);

export const arrow = (from: m.Point, to: m.Point, color: m.Color = DIM, width = 3): m.Mobject =>
  m.Arrow(from, to, { buff: 0, color, strokeWidth: width, tipLength: 0.18 });

/** A grey box with a title and, under it, a detail line (none when `detail` is empty). The box is as wide
 * as its longest line, and at least `minWidth`. */
export function chip(title: string, detail: string, x: number, y: number, color: m.Color = INK, minWidth = 2.2): m.Mobject {
  const top = label(title, color).moveTo([x, detail ? y + 0.25 : y]);
  const lines = detail ? [top, label(detail, DIM).moveTo([x, y - 0.25])] : [top];
  const width = Math.max(minWidth, ...lines.map((l) => l.width + 0.5));
  return m.VGroup(greyBox(x, y, width, detail ? 1.2 : 0.8, 0.25), ...lines);
}
