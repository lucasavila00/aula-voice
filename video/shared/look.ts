import { m } from "@beff/aula";

/** The colours of all the videos. Each colour has one meaning. */
export const TOKEN = "#8AB4F8"; // text, tokens and the states that come from them
export const PITCH = "#F2B84B"; // pitch, and all that is made from it
export const VOICING = "#B79CF5"; // voiced frames
export const ENERGY = "#74D68A"; // energy
export const WAVE = "#E6EAF0"; // sound: the wave and its bins
export const NOISE = "#FF8E9E"; // the aperiodic part
export const TEACHER = "#4FD1C5"; // Kokoro, the teacher
export const DIM = "#9AA5B1"; // the state before an edit, axes and secondary text
export const FAINT = "#3A444F"; // frames and guides that nobody reads

/** An area of the frame, in units. */
export interface Box {
  left: number;
  right: number;
  bottom: number;
  top: number;
}

export const midY = (box: Box): number => (box.bottom + box.top) / 2;

/** A text of the videos: 30 by default, and never below 28. */
export const label = (text: string, color: string = DIM, fontSize = 30) => m.Text(text, { fontSize, color });

/** A label at the left end of a row. Its right edge is 0.25 left of the row. */
export const rowLabel = (text: string, box: Box, color: string) => {
  const mob = label(text, color);
  return mob.moveTo([box.left - 0.25 - mob.width / 2, midY(box)]);
};

/** A named part of the model: a rounded box with its name inside. */
export function part(name: string, center: m.Point, width: number, height: number, color: string = DIM) {
  const frame = m.RoundedRectangle({ width, height, cornerRadius: 0.15, color, strokeWidth: 3 });
  frame.setFill(color, { opacity: 0.12 }).moveTo(center);
  return m.VGroup(frame, label(name, "#FFFFFF").moveTo(center));
}
