import { defineChapter, m, say, show } from "@beff/aula";

import { binAxis, binCurve, channelColumn, DIM, FAINT, H, INK, label, LEVEL, NOISE, paragraph, PHASE, PITCH, type Box } from "./kit.ts";

const NOTES = "05-inside-the-head/notes.md";
const DATA = "05-inside-the-head/head.json";
const MODEL = "../src/aula_voice/model.py";

export default defineChapter({
  heading: "Three numbers for each bin",
  metaphor: "the channel column fans out into three curves over the frequency axis",
  camera: "push-in",
  rows: () => {
    const out = H.output.vowel;
    // One scale for the two log magnitudes (top and bottom axes), in log units.
    const LO = -14.5;
    const HI = 4;
    const left = -3.55;
    const right = 6.0;
    const top: Box = { left, right, bottom: 1.3, top: 2.7 };
    const middle: Box = { left, right, bottom: -0.95, top: 0.45 };
    const bottom: Box = { left, right, bottom: -3.2, top: -1.8 };
    const colX = -6.2;
    const colBottom = -3.2;
    const colTop = 2.7;

    /** Faint lines at log values 0 and -10 in a log-magnitude box: the same scale in the top and bottom boxes. */
    const grid = (box: Box): m.Mobject => {
      const parts: m.Mobject[] = [];
      for (const v of [0, -10]) {
        const y = box.bottom + ((box.top - box.bottom) * (v - LO)) / (HI - LO);
        parts.push(m.DashedLine([box.left, y], [box.right, y], { numDashes: 40 }).setStroke(FAINT, { width: 1.5, opacity: 1 }));
        parts.push(label(v === 0 ? "0" : "−10", DIM, 16).moveTo([box.right + 0.25, y]));
      }
      return m.VGroup(...parts);
    };
    /** Faint lines at phase 0 and 10 radians in the phase box. */
    const zeroLine = (box: Box, lo: number, hi: number): m.Mobject => {
      const parts: m.Mobject[] = [];
      for (const v of [0, 10]) {
        const y = box.bottom + ((box.top - box.bottom) * (v - lo)) / (hi - lo);
        parts.push(m.DashedLine([box.left, y], [box.right, y], { numDashes: 40 }).setStroke(FAINT, { width: 1.5, opacity: 1 }));
        parts.push(label(String(v), DIM, 16).moveTo([box.right + 0.25, y]));
      }
      return m.VGroup(...parts);
    };
    const name = (box: Box, first: string, second: string, color: m.Color): m.Mobject => {
      const y = (box.top + box.bottom) / 2;
      return m.VGroup(label(first, color, 17).moveTo([-4.45, y + 0.15]), label(second, DIM, 15).moveTo([-4.45, y - 0.17]));
    };
    /** The source feature back in log units: feature = (log magnitude + 4) / 5. */
    const sourceLog = out.source_feature.map((f) => 5 * f - 4);
    const blue = (): m.Mobject => binCurve(out.log_magnitude, top, LO, HI, LEVEL, 2.5);

    let blueCurve: m.Mobject;

    return [
      paragraph`The output layer maps the two hundred fifty-six channels to nine hundred and three numbers, three for each of the three hundred and one bins.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`After the last block, a layer norm and a linear layer turn the two hundred fifty-six channels into nine hundred and three numbers.`,
      show`The white channel column (the real output of block 8 for frame 66) at the left fans out to the right into three stacked bin axes.``60%`((s) => {
        const column = channelColumn(H.blocks.last_output, colX, colBottom, colTop, 4, INK, 0.4);
        const count = label("256", DIM, 16).moveTo([colX, colBottom - 0.25]);
        s.play(m.FadeIn(column), m.FadeIn(count));
        const colMid = (colBottom + colTop) / 2;
        const fans = [top, middle, bottom].map((box) =>
          m.Line([colX + 0.45, colMid], [-5.25, (box.top + box.bottom) / 2]).setStroke(DIM, { width: 2, opacity: 1 }),
        );
        s.play(m.LaggedStart(...fans.map((f) => m.Create(f)), { lagRatio: 0.25 }));
        s.play(
          m.LaggedStart(
            m.FadeIn(m.VGroup(binAxis(top), grid(top), name(top, "log magnitude", "harmonic", LEVEL))),
            m.FadeIn(m.VGroup(binAxis(middle), zeroLine(middle, -10, 16), name(middle, "phase", "radians", PHASE))),
            m.FadeIn(m.VGroup(binAxis(bottom), grid(bottom), name(bottom, "log magnitude", "aperiodic", NOISE))),
            { lagRatio: 0.3 },
          ),
        );
      }),
      say`That is three numbers for each of the three hundred and one bins.`,

      paragraph`The first number of a bin is the log magnitude of its harmonic part, and its peaks sit on the harmonics of F0.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`The first number is the log magnitude of the bin, the level of its harmonic part.`,
      show`The blue log-magnitude curve of frame 66 (real) draws on the top axis from left to right.``100%`((s) => {
        blueCurve = blue();
        s.play(m.Create(blueCurve, { rateFunc: m.linear, runTime: 4 }));
      }),
      say`Its peaks sit on the harmonics of F0, over the peaks of the source.`,
      show`The amber curve of the source appears faint under the blue curve on the same axis.``30%`((s) => {
        const source = binCurve(sourceLog, top, LO, HI, PITCH, 2).setStroke(PITCH, { width: 2, opacity: 0.45 });
        s.add(source);
        s.bringToFront(blueCurve);
        s.play(m.FadeIn(source));
      }),

      paragraph`The second number is a phase, an angle that the head adds to the source phase.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`The second number is a phase, an angle in radians that the head adds to the phase of the source.`,
      show`The pink phase curve of frame 66 (real) draws on the middle axis.``100%`((s) => {
        s.play(m.Create(binCurve(out.phase, middle, -10, 16, PHASE, 2.5), { rateFunc: m.linear, runTime: 4 }));
      }),

      paragraph`The third number is the log magnitude of the aperiodic part; in this frame it is far smaller than the harmonic part.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`The third number is the log magnitude of the aperiodic part, the part made from noise.`,
      show`The coral aperiodic curve of frame 66 (real) draws on the bottom axis, on the same scale as the top axis.``100%`((s) => {
        s.play(m.Create(binCurve(out.aperiodic, bottom, LO, HI, NOISE, 2.5), { rateFunc: m.linear, runTime: 4 }));
      }),
      say`In this frame its bins average about six thousandths, against about nine tenths for the harmonic part.`,
      show`A faint copy of the blue curve drops onto the bottom axis; the coral curve lies below it at almost every bin.``30%`((s) => {
        const copy = binCurve(out.log_magnitude, bottom, LO, HI, LEVEL, 2).setStroke(LEVEL, { width: 2, opacity: 0.45 });
        s.play(m.TransformFromCopy(blueCurve, copy));
      }),
    ];
  },
});
