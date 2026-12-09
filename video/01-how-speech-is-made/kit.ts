/** The kit of the video "How Speech Is Made": its palette, its theme, the data of the samples and the
 * drawings of the recurring objects. A chapter draws each of them with these functions. */
import { m, type Lexicon, type Reading } from "@beff/aula";
import { paragraph as methodParagraph } from "@beff/aula-method";

import curves from "./curves.json" with { type: "json" };

export const paragraph = methodParagraph;

/** The readings for the voices of aula. */
const aulaReadings: Record<string, Reading> = {
  aula: { phonemes: "ˈWlə" },
  bf_emma: { say: "B F emma" },
  eSpeak: { say: "e speak" },
  F0: { say: "F zero" },
  Fourier: { say: "foo ree ay" },
  fp32: { say: "F P thirty-two" },
  G2P: { say: "G two P" },
  hard_prosody: { say: "hard prosody" },
  mel: { say: "mell" },
  misaki: { say: "mi sah kee" },
  NG: { say: "N G" },
  prosody: { say: "prosody" },
  PyTorch: { say: "pie torch" },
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
/** Secondary text, axes and the plain sample when an edit is drawn on it. */
export const DIM = "#808C98";
/** Faint frames. */
export const FAINT = "#3C4651";
/** Amber: pitch. */
export const PITCH = "#EBB24C";
/** Teal: voicing (the frames that use the vocal folds). */
export const VOICE = "#52B69C";
/** Blue: energy (how loud each frame is). */
export const ENERGY = "#5C8DDA";
/** Green: the wave, the sound that comes out. */
export const WAVE = "#A8DB7D";
/** Violet: tokens and their lengths (durations). */
export const TOKEN = "#AA8DE2";
/** Red: a pitch tracker's label curve, drawn over Kokoro's own amber curve. They differ in places (a difference, not a proven error). */
export const LABEL = "#E4635D";

export const theme: m.Theme = { ...m.theme, background: BG, heading: INK, accent: PITCH, docked: DIM };

// --- the data ------------------------------------------------------------------------------------

/** One token of a sample: its symbol (`null` for a pad), its first frame and its length in frames. */
export interface Token {
  symbol: string | null;
  start: number;
  frames: number;
}

/** One sample of `curves.json`. A frame is 300 samples at 24 kHz: 12.5 ms, 80 frames each second. */
export interface Sample {
  what: string;
  /** The tokens, in order. Their frames add up to the length of the curves. */
  tokens: Token[];
  /** The pitch in Hz of each frame, `null` where the frame is not voiced. */
  hz: (number | null)[];
  /** 1 where the frame is voiced, 0 where it is not. */
  voiced: number[];
  /** The model's log energy of each frame (about -4 for silence, about 1 for a loud vowel). */
  energy: number[];
  /** The largest absolute value of the wave in each frame (0 to 1). */
  peak: number[];
  /** The distance of the sound from the plain sample (mean difference of the log mel spectrograms). */
  mel_distance?: number;
}

/** The teacher's sample: Kokoro's own pitch curve, and the curves of the two pitch trackers. */
export interface TeacherSample {
  what: string;
  tokens: Token[];
  peak: number[];
  kokoro_hz: (number | null)[];
  pyin_hz: (number | null)[];
  rmvpe_hz: (number | null)[];
}

/**
 * The samples by name. Student samples: `main-plain`, `main-durations-equal`, `main-pitch-flat`,
 * `main-pitch-octave-up`, `main-pitch-octave-down`, `main-voicing-all`, `main-voicing-none`,
 * `main-energy-flat` (the sentence "She keeps the fresh bread on the top shelf."), `end-plain`,
 * `end-fall`, `end-rise` ("The train comes at six."), `teacher-run1` and `teacher-run2` ("We walked
 * along the river until it got dark."). The teacher: `teacher-kokoro`.
 */
export type SampleName =
  | "main-plain"
  | "main-durations-equal"
  | "main-pitch-flat"
  | "main-pitch-octave-up"
  | "main-pitch-octave-down"
  | "main-voicing-all"
  | "main-voicing-none"
  | "main-energy-flat"
  | "end-plain"
  | "end-fall"
  | "end-rise"
  | "teacher-run1"
  | "teacher-run2";

const data = curves as unknown as Record<string, Sample | TeacherSample>;

/** A student sample of `curves.json`. */
export function sample(name: SampleName): Sample {
  const found = data[name];
  if (found === undefined) throw new Error(`sample(${name}): not in curves.json`);
  return found as Sample;
}

/** The teacher sample of `curves.json`. */
export function teacher(): TeacherSample {
  return data["teacher-kokoro"] as TeacherSample;
}

/** The number of frames of a sample. */
export function frames(s: Sample | TeacherSample): number {
  return s.peak.length;
}

// --- the drawings --------------------------------------------------------------------------------

/** The place of a plot: its left and right x, and its bottom and top y, in frame units. */
export interface Box {
  left: number;
  right: number;
  bottom: number;
  top: number;
}

/** The x of the start of `frame`, when `total` frames fill the box from left to right. */
export function frameX(box: Box, total: number, frame: number): number {
  return box.left + ((box.right - box.left) * frame) / total;
}

/** The lowest and the highest pitch of every pitch plot, in Hz. The axis is in octaves (log scale). */
export const HZ_RANGE: readonly [number, number] = [60, 500];

/** The y of `hz` in `box`, on the octave axis of `HZ_RANGE`. */
export function hzY(box: Box, hz: number): number {
  const [lo, hi] = HZ_RANGE;
  const t = Math.log2(Math.min(Math.max(hz, lo), hi) / lo) / Math.log2(hi / lo);
  return box.bottom + (box.top - box.bottom) * t;
}

/** The lowest and the highest energy of every energy plot. */
export const ENERGY_RANGE: readonly [number, number] = [-4.2, 1.6];

/** The y of the energy `value` in `box`. */
export function energyY(box: Box, value: number): number {
  const [lo, hi] = ENERGY_RANGE;
  const t = (Math.min(Math.max(value, lo), hi) - lo) / (hi - lo);
  return box.bottom + (box.top - box.bottom) * t;
}

/** A thin baseline under a plot, so that an empty plot can be seen. */
export function baseline(box: Box, color: m.Color = FAINT): m.Mobject {
  return m.Line([box.left, box.bottom - 0.08], [box.right, box.bottom - 0.08]).setStroke(color, { width: 2, opacity: 1 });
}

/**
 * A curve of pitch: `hz` (one value of each frame, `null` where it is not voiced) as lines in `box`, one
 * line for each run of voiced frames. A gap in the curve is a stretch with no pitch. `total` is the number
 * of frames that fill the box (the length of the sample, unless several samples share one time axis).
 */
export function pitchCurve(
  hz: readonly (number | null)[],
  box: Box,
  total: number,
  color: m.Color = PITCH,
  width = 5,
): m.Mobject {
  const runs: m.Mobject[] = [];
  let run: m.Point[] = [];
  const flush = () => {
    if (run.length === 1) run.push([run[0]![0] + 0.02, run[0]![1]]);
    if (run.length >= 2) runs.push(m.Polyline(...run).setStroke(color, { width, opacity: 1 }));
    run = [];
  };
  hz.forEach((value, frame) => {
    if (value === null) flush();
    else run.push([frameX(box, total, frame + 0.5), hzY(box, value)]);
  });
  flush();
  return m.VGroup(...runs);
}

/** A curve of energy: one line through the energy of each frame. */
export function energyCurve(
  energy: readonly number[],
  box: Box,
  total: number,
  color: m.Color = ENERGY,
  width = 5,
): m.Mobject {
  const points = energy.map((value, frame): m.Point => [frameX(box, total, frame + 0.5), energyY(box, value)]);
  return m.VGroup(m.Polyline(...points).setStroke(color, { width, opacity: 1 }));
}

/**
 * The voicing of each frame as a row of bars in `box`: a filled bar for a voiced frame, nothing for a frame
 * that is not voiced. Runs of voiced frames are one bar.
 */
export function voicingBar(voiced: readonly number[], box: Box, total: number, color: m.Color = VOICE): m.Mobject {
  const bars: m.Mobject[] = [];
  let start = -1;
  const close = (end: number) => {
    if (start < 0) return;
    const x0 = frameX(box, total, start);
    const x1 = frameX(box, total, end);
    bars.push(
      m
        .Rectangle({ width: x1 - x0, height: box.top - box.bottom })
        .setStroke(color, { width: 0 })
        .setFill(color, { opacity: 0.85 })
        .moveTo([(x0 + x1) / 2, (box.top + box.bottom) / 2]),
    );
    start = -1;
  };
  voiced.forEach((v, frame) => {
    if (v > 0.5 && start < 0) start = frame;
    else if (v <= 0.5) close(frame);
  });
  close(voiced.length);
  return m.VGroup(...bars);
}

/** The wave as a mirrored outline of its peaks in `box`: one closed shape around the middle line. */
export function waveShape(peak: readonly number[], box: Box, total: number, color: m.Color = WAVE): m.Mobject {
  const mid = (box.top + box.bottom) / 2;
  const half = (box.top - box.bottom) / 2;
  const upper = peak.map((p, frame): m.Point => [frameX(box, total, frame + 0.5), mid + half * Math.min(p * 1.2, 1)]);
  const lower = peak.map((p, frame): m.Point => [frameX(box, total, frame + 0.5), mid - half * Math.min(p * 1.2, 1)]).reverse();
  return m.VGroup(m.Polygon(...upper, ...lower).setStroke(color, { width: 1.5, opacity: 1 }).setFill(color, { opacity: 0.55 }));
}

/**
 * The tokens as boxes in `box`, one box for each token, as wide as its length in frames. The box of a pad
 * token has no symbol. `symbols: false` draws the boxes only. With `symbols: true`, each token whose box
 * is wide enough for a readable glyph (engine MIN_FONT 14, TEXT_GAP 0.06) gets its phoneme inside the box;
 * narrower marks stay empty. The result is a group of the boxes, then a group of the symbols.
 */
export function tokenStrip(
  tokens: readonly Token[],
  box: Box,
  total: number,
  opts: { symbols?: boolean; fontSize?: number; minFrames?: number } = {},
): m.Mobject {
  const { symbols = true, fontSize = 16, minFrames = 4 } = opts;
  const boxes: m.Mobject[] = [];
  const labels: m.Mobject[] = [];
  for (const token of tokens) {
    const x0 = frameX(box, total, token.start);
    const x1 = frameX(box, total, token.start + token.frames);
    const center: m.Point = [(x0 + x1) / 2, (box.top + box.bottom) / 2];
    boxes.push(
      m
        .Rectangle({ width: Math.max(x1 - x0 - 0.02, 0.01), height: box.top - box.bottom })
        .setStroke(TOKEN, { width: 1.5, opacity: 1 })
        .setFill(TOKEN, { opacity: token.symbol === null ? 0.08 : 0.25 })
        .moveTo(center),
    );
    if (symbols && token.symbol !== null && token.frames >= minFrames) {
      const maxW = x1 - x0 - 0.06;
      if (maxW > 0.08) {
        const glyph = token.symbol === " " ? "·" : token.symbol;
        const label = m.Text(glyph, { fontSize, color: INK }).moveTo(center);
        if (label.width <= maxW) labels.push(label);
      }
    }
  }
  return m.VGroup(m.VGroup(...boxes), m.VGroup(...labels));
}
