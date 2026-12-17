/** The kit of the video "The Head": its palette, its theme and the paragraph of the method.
 * Schematic machine drawings with real rates/shapes from the code. No sample curves from curves.json. */
import { m, type Lexicon, type Reading } from "@beff/aula";
import { paragraph as methodParagraph } from "@beff/aula-method";

export const paragraph = methodParagraph;

/** The readings for the voices of aula. */
const aulaReadings: Record<string, Reading> = {
  aula: { phonemes: "ˈWlə" },
  ConvNeXt: { say: "conv next" },
  CPP: { say: "C P P" },
  CumSum: { say: "cum sum" },
  Fourier: { say: "foo ree ay" },
  STFT: { say: "S T F T" },
  iSTFT: { say: "inverse S T F T" },
  hash32: { say: "hash thirty-two" },
  HF: { say: "H F" },
  kHz: { say: "kilohertz" },
  Hz: { say: "hertz" },
  Hann: { say: "han" },
  F0: { say: "F zero" },
  dB: { say: "decibels" },
  aperiodic: { say: "ay periodic" },
  ONNX: { say: "onix" },
  opset: { say: "op set" },
  phasor: { say: "fay zor" },
  mel: { say: "mel" },
  PyTorch: { say: "pie torch" },
  RPD: { say: "R P D" },
  RTX: { say: "R T X" },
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

// --- colours: each one keeps one meaning in the whole video --------------------------------------

export const BG = "#11151B";
/** Neutral text and lines. */
export const INK = "#EEEAE2";
/** Secondary text, axes and structure. */
export const DIM = "#808C98";
/** Faint frames. */
export const FAINT = "#3C4651";
/** Amber: pitch / F0 / the harmonic source only. */
export const PITCH = "#EBB24C";
/** Teal: voicing. */
export const VOICE = "#52B69C";
/** Blue: energy curves and spectrum magnitude (loudness / level). */
export const ENERGY = "#5C8DDA";
/** Green: the wave. */
export const WAVE = "#A8DB7D";
/** Violet: body input / tokens (same as other videos' TOKEN). */
export const TOKEN = "#AA8DE2";
/** Violet (alias): phase / the aperiodic noise — same hue as TOKEN; phase marks use stroke, tokens use fill. */
export const PHASE = "#AA8DE2";
/** Red: a fault or a broken harmonic. */
export const FAULT = "#E4635D";

export const theme: m.Theme = { ...m.theme, background: BG, heading: INK, accent: PITCH, docked: DIM };

// --- schematic drawing helpers -------------------------------------------------------------------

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

/** A sine polyline from x0 to x1 around height y. Schematic only. */
export function sinePoints(x0: number, x1: number, y: number, amp: number, cycles: number, phase = 0, n = 80): m.Point[] {
  const out: m.Point[] = [];
  for (let i = 0; i <= n; i++) {
    const t = i / n;
    out.push([x0 + (x1 - x0) * t, y + amp * Math.sin(2 * Math.PI * cycles * t + phase)]);
  }
  return out;
}

/** Schematic harmonic lines in a frequency strip: solid below breakHz, dashed/fault above. */
export function harmonicLines(
  box: Box,
  count: number,
  breakAt: number,
  color: m.Color,
  faultColor: m.Color,
): m.Mobject {
  const lines: m.Mobject[] = [];
  for (let i = 0; i < count; i++) {
    const y = box.bottom + ((i + 0.5) / count) * (box.top - box.bottom);
    const mid = box.left + (box.right - box.left) * breakAt;
    const low = m.Line([box.left, y], [mid, y]).setStroke(color, { width: 2.5, opacity: 0.9 });
    const high = m
      .DashedLine([mid, y], [box.right, y], { numDashes: 10 })
      .setStroke(faultColor, { width: 2.5, opacity: 0.85 });
    lines.push(low, high);
  }
  return m.VGroup(...lines);
}
