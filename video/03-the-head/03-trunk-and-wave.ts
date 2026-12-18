import { AulaChapter, m, say, show } from "@beff/aula";

import {
  arrow,
  DIM,
  ENERGY,
  FAINT,
  greyBox,
  INK,
  label,
  paragraph,
  PHASE,
  PITCH,
  WAVE,
  sinePoints,
} from "./kit.ts";

const NOTES = "03-the-head/notes.md";
const MODEL = "../docs/model.md";
const CODE = "../src/aula_voice/model.py";
const ARCH = "../docs/arch/run-6-arm-23.md";

/** Schematic bin centres for one octave-ish strip (not all 301). Indices mark harmonic-ish slots. */
const N_BINS = 24;
const BIN_LEFT = -5.2;
const BIN_RIGHT = 4.6;
const BIN_Y = 0.35;
const BIN_H = 1.1;

function binX(i: number): number {
  return BIN_LEFT + ((i + 0.5) / N_BINS) * (BIN_RIGHT - BIN_LEFT);
}

function binRect(i: number, fill: m.Color, opacity: number, height = BIN_H): m.Mobject {
  const width = (BIN_RIGHT - BIN_LEFT) / N_BINS - 0.04;
  return m
    .Rectangle({ width, height })
    .setStroke(FAINT, { width: 1, opacity: 0.9 })
    .setFill(fill, { opacity })
    .moveTo([binX(i), BIN_Y]);
}

function stage(title: string, detail: string, x: number, y: number, color: m.Color = INK): m.Mobject {
  const box = greyBox(x, y, 2.9, 1.15, 0.25);
  return m.VGroup(box, label(title, color).moveTo([x, y + 0.22]), label(detail, DIM).moveTo([x, y - 0.28]));
}

export default AulaChapter({
  id: "trunk-and-wave",
  heading: say`One frame: trunk to wave`,
  metaphor:
    "a grid of three hundred and one frequency bins fills with magnitude and phase, then an inverse STFT writes three hundred samples.",
  camera: "off",
  timeline: () => {
    let why: m.Mobject;
    let grid: m.Mobject;
    let harmonics: m.Mobject;
    let trunkOut: m.Mobject;
    let phaseNote: m.Mobject;
    let assembled: m.Mobject;

    // 0–12 kHz schematic, 0.5 kHz for each bin. The source is full up to 2.5 kHz (5/24 of the axis),
    // fades on a raised cosine over one octave, and ends at 5 kHz (CUT, 10/24 of the axis).
    const FADE = Math.round((2.5 / 12) * N_BINS); // index 5
    const CUT = Math.round((5 / 12) * N_BINS); // index 10
    const edgeX = (i: number): number => BIN_LEFT + (i / N_BINS) * (BIN_RIGHT - BIN_LEFT);
    const harmIdx = [1, 2, 3, 4, 5, 6, 7, 8, 9].filter((i) => i < CUT);
    // fade_level of model.py at the centre of bin i: 1 below 2.5 kHz, then 0.5 + 0.5 cos(pi x), x in octaves.
    const fadeLevel = (i: number): number => {
      const x = Math.min(Math.max(Math.log2((i + 0.5) / FADE), 0), 1);
      return 0.5 + 0.5 * Math.cos(Math.PI * x);
    };

    return [
      paragraph`Pitch and breath are structure in a row of frequency bins — lines at multiples of F0, and a floor between them — so the trunk edits that grid instead of writing each sample. For each frame the harmonic source already lights bins at F0, two F0, three F0, full up to two and a half kilohertz and fading out to five kilohertz.`({
        sources: [NOTES, CODE, MODEL, ARCH],
      }),
      say`Pitch and breath are structure in a row of frequency bins.`,
      show`An empty row of bins fades in across the middle. Labels: 0 Hz and 12 kHz under it; a dashed mark at 2.5 kHz and a solid amber mark at 5 kHz above it.``40%`((s) => {
        const cells = m.VGroup(...Array.from({ length: N_BINS }, (_, i) => binRect(i, FAINT, 0.15)));
        const axis = m.Line([BIN_LEFT, BIN_Y - BIN_H / 2 - 0.15], [BIN_RIGHT, BIN_Y - BIN_H / 2 - 0.15]).setStroke(
          DIM,
          { width: 2, opacity: 1 },
        );
        const left = label("0 Hz", DIM).moveTo([BIN_LEFT - 0.6, BIN_Y - BIN_H / 2 - 0.15]);
        const fadeLabel = label("2.5 kHz", DIM).moveTo([edgeX(FADE), BIN_Y + BIN_H / 2 + 0.6]);
        const mid = label("5 kHz", PITCH).moveTo([edgeX(CUT), BIN_Y + BIN_H / 2 + 0.6]);
        const right = label("12 kHz", DIM).moveTo([BIN_RIGHT + 0.8, BIN_Y - BIN_H / 2 - 0.15]);
        const fade = m.DashedVMobject(m.Line([edgeX(FADE), BIN_Y - BIN_H / 2], [edgeX(FADE), BIN_Y + BIN_H / 2]), { numDashes: 6 })
          .setStroke(DIM, { width: 2.5, opacity: 0.9 });
        const cut = m
          .Line([edgeX(CUT), BIN_Y - BIN_H / 2], [edgeX(CUT), BIN_Y + BIN_H / 2])
          .setStroke(PITCH, { width: 2.5, opacity: 0.9 });
        why = m.VGroup(cells, axis, left, fadeLabel, mid, right, fade, cut);
        grid = cells;
        s.play(m.FadeIn(cells, axis, left, fadeLabel, mid, right), m.Create(fade), m.Create(cut));
      }),
      say`The harmonic source lights bins at F0, two F0, three F0. They are full up to two and a half kilohertz, and they fade out by five.`,
      show`Amber bars grow in the harmonic slots: full height up to the 2.5 kHz mark, then shorter on a smooth curve to almost nothing at the 5 kHz mark. Bins above 5 kHz stay empty.``40%`((s) => {
        const bars = harmIdx.map((i) => binRect(i, PITCH, 0.75, BIN_H * 0.95 * fadeLevel(i)));
        harmonics = m.VGroup(...bars);
        s.play(m.LaggedStart(...bars.map((b) => m.FadeIn(b)), { lagRatio: 0.12, runTime: 1.6 }));
      }),

      paragraph`Below two and a half kilohertz the lit bins carry the source's own phase; above it the trunk sets the phase. Above five kilohertz the source is empty.`({
        sources: [NOTES, CODE, MODEL],
      }),
      say`Below two and a half kilohertz those bins carry the source's own phase, and above it the trunk sets the phase.`,
      show`Under the axis, two violet spans: 0 to 2.5 kHz labelled source phase, 2.5 to 5 kHz labelled trunk phase.``40%`((s) => {
        const y = BIN_Y - BIN_H / 2 - 0.45;
        const spanSource = m.Line([edgeX(0) + 0.6, y], [edgeX(FADE) - 0.05, y]).setStroke(PHASE, { width: 3, opacity: 1 });
        const spanTrunk = m.Line([edgeX(FADE) + 0.05, y], [edgeX(CUT) - 0.05, y]).setStroke(PHASE, { width: 3, opacity: 1 });
        const sourceLabel = label("source phase", PHASE);
        sourceLabel.moveTo([edgeX(FADE) - 0.1 - sourceLabel.width / 2, y - 0.35]);
        const trunkLabel = label("trunk phase", PHASE);
        trunkLabel.moveTo([edgeX(FADE) + 0.1 + trunkLabel.width / 2, y - 0.35]);
        s.play(m.Create(spanSource), m.Create(spanTrunk), m.FadeIn(sourceLabel, trunkLabel));
        phaseNote = m.VGroup(spanSource, spanTrunk, sourceLabel, trunkLabel);
      }),
      say`Above five kilohertz the source is empty.`,

      paragraph`The trunk then fills every bin: it predicts the magnitude of the harmonic part, a small phase correction on top of the source phase, and an aperiodic magnitude for breath and noise between the lines.`({
        sources: [NOTES, CODE, MODEL],
      }),
      say`The trunk fills every bin: magnitude, a phase correction, and an aperiodic magnitude.`,
      show`Three chips under the grid: magnitude · predicted level, phase Δ · nudge on source phase, aperiodic · noise level.``40%`((s) => {
        trunkOut = m.VGroup(
          stage("magnitude", "level · × 301", -3.6, -1.3, ENERGY),
          stage("phase Δ", "nudge · × 301", 0.0, -1.3, PHASE),
          stage("aperiodic", "breath · × 301", 3.6, -1.3, PHASE),
        );
        s.play(m.FadeOut(phaseNote));
        s.play(m.FadeIn(trunkOut));
      }),

      paragraph`The harmonic spectrum is the predicted magnitude, times the phase correction, times the source phasor — so each harmonic still follows F0 from frame to frame.`({
        sources: [NOTES, CODE, MODEL],
      }),
      say`The harmonic spectrum multiplies predicted magnitude and phase correction by the source's phase.`,
      show`Blue height grows on the amber harmonic bars — magnitude. Violet ticks mark the phase nudge.``60%`((s) => {
        const taller = harmIdx.map((i, k) =>
          binRect(i, ENERGY, 0.55, BIN_H * (0.7 + 0.25 * Math.exp(-0.25 * k))),
        );
        const ticks = m.VGroup(
          ...harmIdx.map((i) =>
            m
              .Line([binX(i), BIN_Y + BIN_H / 2 + 0.08], [binX(i), BIN_Y + BIN_H / 2 + 0.28])
              .setStroke(PHASE, { width: 2.5, opacity: 1 }),
          ),
        );
        s.play(m.LaggedStart(...taller.map((b, k) => m.Transform(harmonics.submobjects[k]!, b)), { lagRatio: 0.1 }));
        s.play(m.FadeIn(ticks));
        harmonics = m.VGroup(harmonics, ticks);
      }),
      say`So each harmonic still follows F0 from frame to frame.`,

      paragraph`The aperiodic spectrum is a level in every bin, times the spectrum of a fixed noise. The two spectra add. Magnitude here is a continuous level: the source marks where the lines sit; the trunk writes how loud each bin is.`({
        sources: [NOTES, CODE, MODEL],
      }),
      say`The aperiodic part puts a level in every bin, on a fixed noise. That includes the bins between the lines and above five kilohertz.`,
      show`A faint violet floor fills every empty bin, including above 5 kHz.``35%`((s) => {
        const between = m.VGroup(
          ...Array.from({ length: N_BINS }, (_, i) => i)
            .filter((i) => !harmIdx.includes(i))
            .map((i) => binRect(i, PHASE, 0.35, 0.35 + 0.12 * Math.sin(i * 0.7))),
        );
        s.play(m.FadeIn(between), { runTime: 2 });
        assembled = m.VGroup(grid, harmonics, between);
      }),
      say`The source marks where the lines sit, and the trunk writes a continuous level for each bin.`,

      paragraph`The noise is a fixed wave in time: sample n is a hash of n, scaled to zero mean and unit variance. The head takes its STFT with the frames and the window of the head, so each noise bin has a mean power of one, and the trunk's level scales it.`({
        sources: [NOTES, CODE, MODEL],
      }),
      say`The noise is a fixed wave in time, and each of its samples is a hash of the sample's index.`,
      show`A thin violet noise trace grows from left to right above the bin row, with the label noise · sample n = hash(n).``60%`((s) => {
        const points: m.Point[] = [];
        for (let i = 0; i <= 120; i++) {
          const r = Math.sin((i + 1) * 12.9898) * 43758.5453;
          points.push([BIN_LEFT + (i / 120) * 6.0, 2.0 + 0.32 * (r - Math.floor(r) - 0.5)]);
        }
        const trace = m.VMobject().setPointsAsCorners(points).setStroke(PHASE, { width: 2, opacity: 0.9 });
        const name = label("noise · sample n = hash(n)", PHASE);
        name.moveTo([BIN_LEFT + 6.15 + name.width / 2, 2.0]);
        s.play(m.Create(trace, { runTime: 1.4 }), m.FadeIn(name));
        why = m.VGroup(why, trace, name);
      }),
      say`The head takes its STFT with the same window, and the trunk's level scales each noise bin.`,

      paragraph`Across frames the same grid repeats: each frame has its own three hundred and one complex bins.`({
        sources: [NOTES, CODE, MODEL],
      }),
      say`Across frames the same grid repeats: each frame has its own three hundred and one complex bins.`,
      show`The three chips and the Hz axis labels leave. Two faint copies of the bin row stack above and below — neighbouring frames — with labels frame t−1, t and t+1.``50%`((s) => {
        // Drop axis captions before stacking so they do not cross the copied bin fills.
        s.play(m.FadeOut(trunkOut, why));
        const up = assembled.copy().shift([0, 1.55]).setOpacity(0.35);
        const down = assembled.copy().shift([0, -1.55]).setOpacity(0.35);
        const tLabels = m.VGroup(
          label("frame t−1", DIM).moveTo([5.6, BIN_Y + 1.55]),
          label("frame t", INK).moveTo([5.6, BIN_Y]),
          label("frame t+1", DIM).moveTo([5.6, BIN_Y - 1.55]),
        );
        s.play(m.FadeIn(up, down, tLabels));
        assembled = m.VGroup(assembled, up, down, tLabels);
      }),

      paragraph`The inverse STFT turns one frame's bins into a six-hundred-sample window, then hop three hundred with overlap-add keeps three hundred new samples — twelve and a half milliseconds — and stitches the frames into a continuous wave.`({
        sources: [NOTES, CODE, MODEL],
      }),
      say`The inverse STFT turns one frame's bins into a window. Overlap-add with a hop of three hundred keeps three hundred new samples.`,
      show`The grid leaves. A green wave grows: 300 samples. Under it: soft window · hop 300 · overlap-add.``50%`((s) => {
        const w = m.VMobject().setPointsAsCorners(sinePoints(-4.5, 4.5, 0.4, 0.85, 6)).setStroke(WAVE, { width: 3.5, opacity: 1 });
        const wName = label("300 samples / frame", WAVE).moveTo([0, -1.0]);
        const tip = label("soft window · hop 300 · overlap-add", DIM).moveTo([0, -1.55]);
        s.play(m.FadeOut(assembled), m.Create(w, { runTime: 1.6 }), m.FadeIn(wName, tip));
      }),
      say`A soft window weights the edges; overlap-add blends the hops.`,
    ];
  },
});
