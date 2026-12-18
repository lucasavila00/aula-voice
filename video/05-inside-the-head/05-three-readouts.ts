import { AulaChapter, m, say, show } from "@beff/aula";

import { binAxis, binCurve, channelColumn, DIM, FAINT, H, INK, label, LEVEL, logCurve, logGrid, NOISE, paragraph, PHASE, PITCH, type Box } from "./kit.ts";

const NOTES = "05-inside-the-head/notes.md";
const DATA = "05-inside-the-head/head.json";
const MODEL = "../src/aula_voice/model.py";

export default AulaChapter({
  id: "three-readouts",
  heading: say`Three numbers for each bin`,
  metaphor: "the channel column fans out into three curves over the frequency axis",
  camera: "push-in",
  timeline: () => {
    const out = H.output.vowel;
    // One scale for the two log magnitudes (top and bottom axes), in log units: the kit's LOG_LO to LOG_HI.
    const left = -3.2;
    const right = 6.0;
    const top: Box = { left, right, bottom: 2.1, top: 3.1 };
    const middle: Box = { left, right, bottom: 0.45, top: 1.45 };
    const bottom: Box = { left, right, bottom: -1.2, top: -0.2 };
    const colX = -6.4;
    const colBottom = -1.2;
    const colTop = 3.1;
    const NAME_RIGHT = -3.4; // the names of the axes end here

    /** Faint lines at phase 0 and 10 radians in the phase box. */
    const zeroLine = (box: Box, lo: number, hi: number): m.Mobject => {
      const parts: m.Mobject[] = [];
      for (const v of [0, 10]) {
        const y = box.bottom + ((box.top - box.bottom) * (v - lo)) / (hi - lo);
        parts.push(m.DashedVMobject(m.Line([box.left, y], [box.right, y]), { numDashes: 40 }).setStroke(FAINT, { width: 1.5, opacity: 1 }));
        parts.push(label(String(v), DIM).moveTo([box.right + 0.25, y]));
      }
      return m.VGroup(...parts);
    };
    const name = (box: Box, first: string, second: string, color: m.Color): m.Mobject => {
      const y = (box.top + box.bottom) / 2;
      return m.VGroup(
        label(first, color).moveTo([NAME_RIGHT, y + 0.23], { alignedEdge: m.RIGHT }),
        label(second, DIM).moveTo([NAME_RIGHT, y - 0.23], { alignedEdge: m.RIGHT }),
      );
    };
    /** The source feature back in log units: feature = (log magnitude + 4) / 5. */
    const sourceLog = out.source_feature.map((f) => 5 * f - 4);
    const blue = (): m.Mobject => logCurve(out.log_magnitude, top, LEVEL);

    let blueCurve: m.Mobject;

    return [
      paragraph`The output layer maps the two hundred fifty-six channels to nine hundred and three numbers, three for each of the three hundred and one bins.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`After the last block comes a layer norm and a linear layer. They turn the two hundred fifty-six channels into nine hundred and three numbers.`,
      show`The white channel column (the real output of block 8 for frame 66) at the left fans out to the right into three stacked bin axes.``60%`((s) => {
        const column = channelColumn(H.blocks.last_output, colX, colBottom, colTop, 4, INK, 0.3);
        const count = label("256", DIM).moveTo([colX, colBottom - 0.25]);
        s.play(m.FadeIn(column), m.FadeIn(count));
        const colMid = (colBottom + colTop) / 2;
        const fans = [top, middle, bottom].map((box) =>
          m.Line([colX + 0.35, colMid], [-5.75, (box.top + box.bottom) / 2]).setStroke(DIM, { width: 2, opacity: 1 }),
        );
        s.play(m.LaggedStart(...fans.map((f) => m.Create(f)), { lagRatio: 0.25 }));
        s.play(
          m.LaggedStart(
            m.FadeIn(m.VGroup(binAxis(top), logGrid(top), name(top, "log magnitude", "harmonic", LEVEL))),
            m.FadeIn(m.VGroup(binAxis(middle), zeroLine(middle, -10, 16), name(middle, "phase", "radians", PHASE))),
            m.FadeIn(m.VGroup(binAxis(bottom), logGrid(bottom), name(bottom, "log magnitude", "aperiodic", NOISE))),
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
        const source = logCurve(sourceLog, top, PITCH, 2).setStroke(PITCH, { width: 2, opacity: 0.45 });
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
        s.play(m.Create(logCurve(out.aperiodic, bottom, NOISE), { rateFunc: m.linear, runTime: 4 }));
      }),
      say`In this frame its bins average about six thousandths, against about nine tenths for the harmonic part.`,
      show`A faint copy of the blue curve drops onto the bottom axis; the coral curve lies below it at almost every bin.``30%`((s) => {
        const copy = logCurve(out.log_magnitude, bottom, LEVEL, 2).setStroke(LEVEL, { width: 2, opacity: 0.45 });
        s.play(m.TransformFromCopy(blueCurve, copy));
      }),
    ];
  },
});
