/** The kit of the video "Inside the Head": its palette, its theme, the real values of `head.json` and the
 * drawings of the recurring objects. A chapter draws each recurring object with these functions. */
import { m, type Lexicon, type Reading } from "@beff/aula";
import { paragraph as methodParagraph } from "@beff/aula-method";

import raw from "./head.json" with { type: "json" };

export const paragraph = methodParagraph;

/** The readings for the voices of aula. */
const aulaReadings: Record<string, Reading> = {
  aula: { phonemes: "ˈWlə" },
  ConvNeXt: { say: "conv next" },
  STFT: { say: "S T F T" },
  FFT: { say: "F F T" },
  GELU: { say: "gee loo" },
  hash32: { say: "hash thirty-two" },
  kHz: { say: "kilohertz" },
  Hz: { say: "hertz" },
  Hann: { say: "han" },
  F0: { say: "F zero" },
  aperiodic: { say: "ay periodic" },
  phasor: { say: "fay zor" },
  phasors: { say: "fay zors" },
  gamma: { say: "gamma" },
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
/** Neutral text, and the channels of the trunk (the 256 values of a frame). */
export const INK = "#EEEAE2";
/** Secondary text, axes and structure. */
export const DIM = "#808C98";
/** Faint frames and grid. */
export const FAINT = "#3C4651";
/** Amber: pitch, F0 and the harmonic source only. */
export const PITCH = "#EBB24C";
/** Teal: voicing. */
export const VOICE = "#52B69C";
/** Blue: magnitude (the level of a bin). */
export const LEVEL = "#5C8DDA";
/** Pink: the trunk's phase. */
export const PHASE = "#E07BD0";
/** Coral: the aperiodic part (the noise). */
export const NOISE = "#E8875F";
/** Green: the wave (samples of sound). */
export const WAVE = "#A8DB7D";
/** Violet: tokens and the body input. */
export const TOKEN = "#AA8DE2";

export const theme: m.Theme = { ...m.theme, background: BG, heading: INK, accent: PITCH, docked: DIM };

// --- the data (head.json, written by src/aula_voice/head_inside.py from release v0.2.12) ------------

export interface Token {
  symbol: string | null;
  start: number;
  frames: number;
}

export interface FrameOutput {
  frame: number;
  f0: number;
  voiced: number;
  log_magnitude: number[];
  phase: number[];
  aperiodic: number[];
  harmonic_magnitude: number[];
  aperiodic_magnitude: number[];
  source_feature: number[];
  /** The magnitude of each bin of the sum of the two parts. */
  magnitude: number[];
}

export interface Phasors {
  frame: number;
  bin: number;
  hz: number;
  source_angle: number;
  source_magnitude: number;
  trunk_angle: number;
  output_angle: number;
  magnitude: number;
}

export interface HeadData {
  release: string;
  sentence: string;
  settings: {
    sample_rate: number;
    hop: number;
    window: number;
    bins: number;
    bin_hz: number;
    channels: number;
    head_channels: number;
    head_inner: number;
    head_blocks: number;
    head_kernel: number;
    harmonic_limit_hz: number;
    fade_end_hz: number;
    input_band_first_bin: number;
    output_band_first_bin: number;
    field_first: number;
    field_last: number;
  };
  /** The frames [first, last) that the strip and the clips keep. */
  view: [number, number];
  tokens: Token[];
  frames: { vowel: number; s: number; t: number; stop: [number, number]; stop_vowel: number };
  curves: {
    f0: (number | null)[];
    energy: number[];
    peak: number[];
    peak_harmonic: number[];
    peak_aperiodic: number[];
    aperiodic_level: number[];
    harmonic_level: number[];
    /** The pull of each input frame on the output of frame 66 (0 to 1; 0 outside the receptive field). */
    reach: number[];
  };
  input: {
    frame: number;
    /** Frames 63 to 69: the 192 body values of each. */
    hidden: number[][];
    /** Frames 63 to 69: pitch, voicing, energy. */
    condition: number[][];
    embedded: number[];
    source_in: number[];
    block_input: number[];
  };
  source: {
    frame: number;
    f0: number;
    /** The 600 samples of the source in the window of frame 66. */
    samples: number[];
    magnitude: number[];
    feature_log_magnitude: number[];
    feature_cos: number[];
    feature_sin: number[];
  };
  block: {
    frame: number;
    kernel: number;
    input: number[];
    /** Frames 63 to 69: the 256 channels of each, at the input of block 1. */
    input_neighbours: number[][];
    /** The 7 weights of each of the 256 channels of the depthwise convolution of block 1. */
    depthwise_weight: number[][];
    /** The bias of each of the 256 channels of the depthwise convolution of block 1. */
    depthwise_bias: number[];
    depthwise: number[];
    normed: number[];
    /** The 768 values of the expansion, before the GELU. */
    inner: number[];
    /** The same 768 values after the GELU. */
    expanded: number[];
    projected: number[];
    gamma: number[];
    change: number[];
    output: number[];
  };
  /** `last_output`: the 256 channels of frame 66 after block 8. */
  blocks: { frame: number; gamma_mean_abs: number[]; relative_change: number[]; last_output: number[] };
  output: { vowel: FrameOutput; next: FrameOutput; s: FrameOutput; t: FrameOutput };
  harmonic: { number: number; this: Phasors; next: Phasors; high: Phasors; high_next: Phasors; source_step: number };
  noise: { frame: number; samples: number[]; row_magnitude: number[]; row_angle: number[] };
  istft: {
    frames: { frame: number; start: number; frame_samples: number[] }[];
    envelope: number[];
    output_start: number;
    output: number[];
  };
  stop: { start: number; samples: number[] };
}

export const H = raw as unknown as HeadData;

/** The frame that the video follows (the middle of the vowel of "eight"). */
export const FRAME = H.frames.vowel;

// --- shared geometry ------------------------------------------------------------------------------

/** The place of a plot: its left and right x, and its bottom and top y, in frame units. */
export interface Box {
  left: number;
  right: number;
  bottom: number;
  top: number;
}

export const label = (text: string, color: m.Color = INK, fontSize = 20): m.Mobject => m.Text(text, { fontSize, color });

export const arrow = (from: m.Point, to: m.Point, color: m.Color = DIM, width = 3): m.Mobject =>
  m.Arrow(from, to, { buff: 0, color, strokeWidth: width, tipLength: 0.18 });

/** A grey box with a label: a stage of the machine (structure). */
export function stage(x: number, y: number, width: number, height: number, text: string, fontSize = 20): m.Mobject {
  const box = m
    .Rectangle({ width, height })
    .setStroke(DIM, { width: 2, opacity: 1 })
    .setFill(FAINT, { opacity: 0.35 })
    .moveTo([x, y]);
  return m.VGroup(box, label(text, INK, fontSize).moveTo([x, y]));
}

/** The parts of the trunk row: its end boxes, its eight blocks, the links between them and the x of each block. */
export interface TrunkRow {
  first: m.Mobject;
  last: m.Mobject;
  blocks: m.Mobject[];
  links: m.Mobject[];
  /** The x of the centre of each block. */
  xs: number[];
  /** The x of the right edge of the "first layer" box and of the left edge of the "output layer" box. */
  span: [number, number];
}

/**
 * The trunk row at height `y` (structure): a grey "first layer" box at the left, eight grey blocks "1" to "8"
 * in the middle and a grey "output layer" box at the right, linked left to right (an arrow in, lines between
 * the blocks, an arrow out). A chapter plays its parts.
 */
export function trunkRow(y: number): TrunkRow {
  const FIRST_X = -5.65;
  const LAST_X = 5.6;
  const span: [number, number] = [FIRST_X + 0.75, LAST_X - 0.85];
  const xs = Array.from({ length: H.settings.head_blocks }, (_, i) => -3.85 + i * 1.1);
  const blocks = xs.map((x, i) => stage(x, y, 0.75, 0.5, `${i + 1}`, 18));
  const links: m.Mobject[] = [arrow([span[0], y], [xs[0]! - 0.375, y])];
  for (let i = 0; i + 1 < xs.length; i++) {
    links.push(m.Line([xs[i]! + 0.375, y], [xs[i + 1]! - 0.375, y]).setStroke(DIM, { width: 2, opacity: 1 }));
  }
  links.push(arrow([xs[xs.length - 1]! + 0.375, y], [span[1], y]));
  return {
    first: stage(FIRST_X, y, 1.5, 0.5, "first layer", 18),
    last: stage(LAST_X, y, 1.7, 0.5, "output layer", 18),
    blocks,
    links,
    xs,
    span,
  };
}

// --- recurring object 1: the frame strip ----------------------------------------------------------

/** The x of the start of `frame` in the strip `box` (the frames of `H.view` fill it). */
export function stripX(box: Box, frame: number): number {
  const [first, last] = H.view;
  return box.left + ((box.right - box.left) * (frame - first)) / (last - first);
}

/**
 * The frame strip: the sentence on a time axis. A row of violet token boxes (each as wide as its frames) at
 * the bottom of `box`, and the green wave outline (the real peak of each frame) above it. The tokens take
 * the lower quarter of the box. Returns a group: [token boxes, wave].
 */
export function frameStrip(box: Box, peak: readonly number[] = H.curves.peak, color: m.Color = WAVE): m.Mobject {
  const [first, last] = H.view;
  const tokenTop = box.bottom + (box.top - box.bottom) * 0.25;
  const boxes: m.Mobject[] = [];
  for (const token of H.tokens) {
    const a = Math.max(token.start, first);
    const b = Math.min(token.start + token.frames, last);
    if (b <= a) continue;
    const x0 = stripX(box, a);
    const x1 = stripX(box, b);
    boxes.push(
      m
        .Rectangle({ width: Math.max(x1 - x0 - 0.02, 0.01), height: tokenTop - box.bottom })
        .setStroke(TOKEN, { width: 1.2, opacity: 1 })
        .setFill(TOKEN, { opacity: token.symbol === null ? 0.08 : 0.25 })
        .moveTo([(x0 + x1) / 2, (box.bottom + tokenTop) / 2]),
    );
  }
  return m.VGroup(m.VGroup(...boxes), waveOutline({ ...box, bottom: tokenTop + 0.08 }, peak, color));
}

/** The wave as a mirrored outline of its peak in each frame of `H.view`, in `box`. */
export function waveOutline(box: Box, peak: readonly number[], color: m.Color = WAVE): m.Mobject {
  const [first, last] = H.view;
  const mid = (box.top + box.bottom) / 2;
  const half = (box.top - box.bottom) / 2;
  const upper: m.Point[] = [];
  const lower: m.Point[] = [];
  for (let f = first; f < last; f++) {
    const h = half * Math.min((peak[f] ?? 0) / 0.75, 1);
    upper.push([stripX(box, f + 0.5), mid + h]);
    lower.push([stripX(box, f + 0.5), mid - h]);
  }
  return m.Polygon(...upper, ...lower.reverse()).setStroke(color, { width: 1.5, opacity: 1 }).setFill(color, { opacity: 0.5 });
}

/** The white outline that marks frames [from, to) on the strip `box` (one frame by default). */
export function frameMarker(box: Box, from: number = FRAME, to: number = from + 1, color: m.Color = INK): m.Mobject {
  const x0 = stripX(box, from);
  const x1 = stripX(box, to);
  return m
    .Rectangle({ width: Math.max(x1 - x0, 0.04), height: box.top - box.bottom + 0.16 })
    .setStroke(color, { width: 2.5, opacity: 1 })
    .setFill(color, { opacity: 0.08 })
    .moveTo([(x0 + x1) / 2, (box.top + box.bottom) / 2]);
}

// --- recurring object 2: the channel column ------------------------------------------------------

/**
 * A column of values (for example the 256 channels of a frame): one horizontal tick per value, top to
 * bottom, centred on a thin vertical midline at `x`. A tick goes right for a positive value and left for a
 * negative one; `scale` is the value that reaches `halfWidth`. Ticks are clipped at `halfWidth`.
 */
export function channelColumn(
  values: readonly number[],
  x: number,
  bottom: number,
  top: number,
  scale: number,
  color: m.Color = INK,
  halfWidth = 0.45,
): m.Mobject {
  const n = values.length;
  const step = (top - bottom) / n;
  const ticks: m.Mobject[] = [];
  values.forEach((v, i) => {
    const y = top - (i + 0.5) * step;
    const len = Math.max(-halfWidth, Math.min(halfWidth, (v / scale) * halfWidth));
    if (Math.abs(len) < 0.004) return;
    ticks.push(m.Line([x, y], [x + len, y]).setStroke(color, { width: Math.max(0.6, Math.min(2.5, step * 60)), opacity: 0.9 }));
  });
  const mid = m.Line([x, bottom], [x, top]).setStroke(FAINT, { width: 1.5, opacity: 1 });
  return m.VGroup(mid, ...ticks);
}

// --- recurring object 3: the bin axis -------------------------------------------------------------

/** The x of bin `b` (0 to 300) in `box`. */
export function binX(box: Box, b: number): number {
  return box.left + ((box.right - box.left) * b) / (H.settings.bins - 1);
}

/** The x of `hz` in `box` (0 to 12 kHz). */
export function hzX(box: Box, hz: number): number {
  return binX(box, hz / H.settings.bin_hz);
}

/**
 * The bin axis: frequency from 0 to 12 kHz, left to right, under `box`. Ticks at 0, 2.5, 5 and 12 kHz. With
 * `edges`, an amber dashed line at the band limit (2,500.8 Hz) and a faint amber line at the end of the soft
 * edge (5,001.6 Hz), from the bottom to the top of the box.
 */
export function binAxis(box: Box, edges = true): m.Mobject {
  const parts: m.Mobject[] = [m.Line([box.left, box.bottom], [box.right, box.bottom]).setStroke(DIM, { width: 2, opacity: 1 })];
  for (const [hz, text] of [
    [0, "0"],
    [2500, "2.5"],
    [5000, "5"],
    [12000, "12 kHz"],
  ] as const) {
    const x = hzX(box, hz);
    parts.push(m.Line([x, box.bottom], [x, box.bottom - 0.08]).setStroke(DIM, { width: 2, opacity: 1 }));
    parts.push(label(text, DIM, 16).moveTo([x, box.bottom - 0.25]));
  }
  if (edges) {
    const limit = hzX(box, H.settings.harmonic_limit_hz);
    const end = hzX(box, H.settings.fade_end_hz);
    parts.push(m.DashedLine([limit, box.bottom], [limit, box.top], { numDashes: 12 }).setStroke(PITCH, { width: 2, opacity: 0.9 }));
    parts.push(m.Line([end, box.bottom], [end, box.top]).setStroke(PITCH, { width: 1.5, opacity: 0.4 }));
  }
  return m.VGroup(...parts);
}

/** A curve over the 301 bins in `box`: `values[b]` mapped from [lo, hi] to [bottom, top] (clipped). */
export function binCurve(values: readonly number[], box: Box, lo: number, hi: number, color: m.Color, width = 3): m.Mobject {
  const points = values.map((v, b): m.Point => {
    const t = Math.max(0, Math.min(1, (v - lo) / (hi - lo)));
    return [binX(box, b), box.bottom + (box.top - box.bottom) * t];
  });
  return m.Polyline(...points).setStroke(color, { width, opacity: 1 });
}

/** The one vertical scale of every log-magnitude curve (natural log units, as the head writes them). */
export const LOG_LO = -14.5;
export const LOG_HI = 4;

/** A log-magnitude curve over the bins in `box`, on the one scale [LOG_LO, LOG_HI]. */
export function logCurve(logs: readonly number[], box: Box, color: m.Color, width = 2.5): m.Mobject {
  return binCurve(logs, box, LOG_LO, LOG_HI, color, width);
}

/** The y of the log value `v` in a log-magnitude `box`. */
export function logY(box: Box, v: number): number {
  return box.bottom + ((box.top - box.bottom) * (v - LOG_LO)) / (LOG_HI - LOG_LO);
}

/** Faint dashed lines at log values 0 and -10 across a log-magnitude `box`, with their values at the right. */
export function logGrid(box: Box): m.Mobject {
  const parts: m.Mobject[] = [];
  for (const [v, text] of [
    [0, "0"],
    [-10, "−10"],
  ] as const) {
    const y = logY(box, v);
    parts.push(m.DashedLine([box.left, y], [box.right, y], { numDashes: 40 }).setStroke(FAINT, { width: 1.5, opacity: 1 }));
    parts.push(label(text, DIM, 16).moveTo([box.right + 0.25, y]));
  }
  return m.VGroup(...parts);
}

// --- recurring object 4: the phasor dial ----------------------------------------------------------

/** A dial: a faint circle of radius `r` at `center`, with a faint horizontal line (angle 0). */
export function phasorDial(center: m.Point, r: number): m.Mobject {
  const circle = m.Circle({ radius: r }).setStroke(FAINT, { width: 2, opacity: 1 }).moveTo(center);
  const zero = m.Line([center[0], center[1]], [center[0] + r, center[1]]).setStroke(FAINT, { width: 1.5, opacity: 1 });
  return m.VGroup(circle, zero);
}

/** An arrow from the centre of a dial at `angle` (radians, counter-clockwise from the right), `length` long. */
export function phasorArrow(center: m.Point, angle: number, length: number, color: m.Color, width = 4): m.Mobject {
  const tip: m.Point = [center[0] + length * Math.cos(angle), center[1] + length * Math.sin(angle)];
  return m.Arrow(center, tip, { buff: 0, color, strokeWidth: width, tipLength: 0.16 });
}

// --- recurring object 5: samples and the window ---------------------------------------------------

/** Samples as a line in `box`, left to right; `scale` is the value that reaches the top (and -scale the bottom). */
export function sampleTrace(samples: readonly number[], box: Box, scale: number, color: m.Color = WAVE, width = 2): m.Mobject {
  const n = samples.length;
  const mid = (box.top + box.bottom) / 2;
  const half = (box.top - box.bottom) / 2;
  const points = samples.map((v, i): m.Point => [
    box.left + ((box.right - box.left) * i) / Math.max(n - 1, 1),
    mid + half * Math.max(-1, Math.min(1, v / scale)),
  ]);
  return m.Polyline(...points).setStroke(color, { width, opacity: 1 });
}

/** The periodic Hann window of `size` samples (model.hann): 0.5 - 0.5 cos(2 pi n / size). */
export function hann(size: number = H.settings.window): number[] {
  return Array.from({ length: size }, (_, n) => 0.5 - 0.5 * Math.cos((2 * Math.PI * n) / size));
}

/** The Hann window as a grey hump over `box` (0 at the bottom, 1 at the top). */
export function hannHump(box: Box, color: m.Color = DIM): m.Mobject {
  const w = hann(120);
  const points = w.map((v, i): m.Point => [box.left + ((box.right - box.left) * i) / (w.length - 1), box.bottom + (box.top - box.bottom) * v]);
  return m.Polyline(...points).setStroke(color, { width: 2.5, opacity: 1 });
}
