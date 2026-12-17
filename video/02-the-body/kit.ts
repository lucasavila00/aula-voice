/** Kit for "The Body": schematic palette and helpers. No sample curves. */
import { m, type Lexicon, type Reading } from "@beff/aula";
import { paragraph as methodParagraph } from "@beff/aula-method";

export const paragraph = methodParagraph;

/** The readings for the voices of aula. */
const aulaReadings: Record<string, Reading> = {
  aula: { phonemes: "ˈWlə" },
  F0: { say: "F zero" },
  prosody: { say: "prosody" },
};

/** The lexicon of the video. Phonon reads text, so it takes only the `say` readings, and its own
 * reading of "aula". */
export const lexicon: Lexicon = {
  aula: aulaReadings,
  phonon: {
    ...Object.fromEntries(Object.entries(aulaReadings).filter((e): e is [string, { say: string }] => "say" in e[1])),
    aula: { say: "ow la" },
  },
};

export const BG = "#11151B";
export const INK = "#EEEAE2";
export const DIM = "#808C98";
export const FAINT = "#3C4651";
export const PITCH = "#EBB24C";
export const VOICE = "#52B69C";
export const ENERGY = "#5C8DDA";
export const TOKEN = "#AA8DE2";
export const WAVE = "#A8DB7D";

export const theme: m.Theme = { ...m.theme, background: BG, heading: INK, accent: PITCH, docked: DIM };

export type Box = { left: number; right: number; bottom: number; top: number };

export const label = (text: string, color: m.Color = INK, fontSize = 22): m.Mobject =>
  m.Text(text, { fontSize, color });

export const greyBox = (x: number, y: number, width: number, height: number, fill = 0.35): m.Mobject =>
  m
    .Rectangle({ width, height })
    .setStroke(DIM, { width: 2, opacity: 1 })
    .setFill(FAINT, { opacity: fill })
    .moveTo([x, y]);

export const arrow = (from: m.Point, to: m.Point, color: m.Color = DIM, width = 3): m.Mobject =>
  m.Arrow(from, to, { buff: 0, color, strokeWidth: width, tipLength: 0.18 });

export function chip(title: string, detail: string, x: number, y: number, color: m.Color = INK): m.Mobject {
  const box = greyBox(x, y, 3.2, 1.3, 0.4);
  return m.VGroup(box, label(title, color, 20).moveTo([x, y + 0.28]), label(detail, DIM, 16).moveTo([x, y - 0.28]));
}
