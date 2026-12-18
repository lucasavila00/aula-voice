import { AulaChapter, m, say, show } from "@beff/aula";

import { type Box, DIM, FRAME, frameMarker, frameStrip, H, INK, label, paragraph, stripX, trunkRow } from "./kit.ts";

const NOTES = "05-inside-the-head/notes.md";
const DATA = "05-inside-the-head/head.json";
const MODEL = "../src/aula_voice/model.py";
const TRACE = "../src/aula_voice/head_inside.py";

export default AulaChapter({
  id: "eight-blocks",
  heading: say`Eight blocks see wider`,
  metaphor: "a white band on the time axis of the sentence that widens with each layer",
  camera: "drift",
  timeline: () => {
    // The row of the eight blocks and the bars of their changes (ratio 0.4 is 0.6 units high).
    const BLOCK_Y = 2.85; // the height of the trunk row in the picture of one block
    const BASE = 1.35;
    const BAR_SCALE = 1.5;
    // The trunk row of the head (the same drawing as in the picture of one block).
    const row = trunkRow(BLOCK_Y);
    const blockX = (i: number): number => row.xs[i]!;
    // The frame strip, the area of the pull curve above it, and the box of the band (both of them).
    const strip: Box = { left: -6.4, right: 6.4, bottom: -1.95, top: -0.75 };
    const pull: Box = { left: strip.left, right: strip.right, bottom: -0.6, top: 0.35 };
    const bandBox: Box = { ...strip, top: pull.top };
    const STEP = (H.settings.head_kernel - 1) / 2; // 3 frames on each side for each convolution
    const band = (k: number): m.Mobject =>
      frameMarker(bandBox, FRAME - STEP * k, FRAME + STEP * k + 1)
        .setStroke(INK, { width: 1.5, opacity: 0.55 })
        .setFill(INK, { opacity: 0.1 });
    const [first, last] = [H.settings.field_first, H.settings.field_last];
    const pullPoint = (f: number): m.Point => [
      stripX(strip, f + 0.5),
      pull.bottom + (pull.top - pull.bottom) * (H.curves.reach[f] ?? 0),
    ];

    let bandRect: m.Mobject;
    // The band label: its three numbers count up in place at each step.
    let count: m.DecimalNumberMobject;
    let lo: m.DecimalNumberMobject;
    let hi: m.DecimalNumberMobject;
    let bandTag: m.Mobject;
    let curve: m.Mobject;

    return [
      paragraph`The eight blocks repeat the same steps with their own weights, and each adds a change to the channels.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`The eight blocks repeat these steps, each with its own weights.`,
      show`The grey trunk row along the top: a "first layer" box, eight blocks 1 to 8 and an "output layer" box, linked left to right; under each block a white bar grows to the real ratio of its change to its input for frame 66.``100%`((s) => {
        s.play(
          m.FadeIn(row.first),
          m.FadeIn(row.last),
          m.FadeIn(m.VGroup(...row.links)),
          m.LaggedStart(...row.blocks.map((b) => m.FadeIn(b)), { lagRatio: 0.15 }),
        );
        const baseLine = m.Line([blockX(0) - 0.7, BASE], [blockX(7) + 0.7, BASE]).setStroke(DIM, { width: 2, opacity: 1 });
        const caption = label(`change ÷ input · frame ${H.blocks.frame}`, DIM).moveTo([0, BASE - 0.3]);
        s.play(m.Create(baseLine), m.FadeIn(caption));
        const bars = H.blocks.relative_change.map((r, i) =>
          m
            .Rectangle({ width: 0.55, height: r * BAR_SCALE })
            .setStroke(INK, { width: 0 })
            .setFill(INK, { opacity: 0.85 })
            .moveTo([blockX(i), BASE + (r * BAR_SCALE) / 2]),
        );
        const values = H.blocks.relative_change.map((r, i) =>
          label(r.toFixed(2), INK).moveTo([blockX(i), BASE + r * BAR_SCALE + 0.17]),
        );
        s.play(m.LaggedStart(...bars.map((b) => m.GrowFromEdge(b, m.DOWN)), { lagRatio: 0.2, runTime: 2 }));
        s.play(m.FadeIn(...values));
      }),
      say`In our frame, each block adds a change of about one fifth to two fifths of its input.`,

      paragraph`Each convolution of seven frames reaches three frames further on each side, and the nine convolutions of the head reach twenty-seven frames on each side.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`Each convolution of seven frames reaches three frames further on each side.`,
      show`The frame strip appears below the blocks, with the white outline of frame 66; a faint white band around it widens to three frames on each side, and the "first layer" box outlines in white.``20%`((s) => {
        const sentence = frameStrip(strip);
        const marker = frameMarker(strip);
        bandRect = band(0);
        s.play(m.FadeIn(sentence), m.FadeIn(marker), m.FadeIn(bandRect));
        count = m.Integer(1, { fontSize: 28, color: INK });
        lo = m.Integer(FRAME - STEP, { fontSize: 28, color: INK, groupWithCommas: false });
        hi = m.Integer(FRAME + STEP, { fontSize: 28, color: INK, groupWithCommas: false });
        bandTag = m
          .VGroup(label("convolutions:", INK), count, label("· frames", INK), lo, label("to", INK), hi)
          .arrange(m.RIGHT, { buff: 0.16 })
          .moveTo([(stripX(strip, FRAME) + stripX(strip, FRAME + 1)) / 2, 0.65]);
        s.play(row.first.submobjects[0]!.animate.setStroke(INK, { width: 2.5, opacity: 1 }), m.Transform(bandRect, band(1)), m.FadeIn(bandTag));
      }),
      say`The input layer and the eight blocks make nine of them, so one output frame sees twenty-seven frames on each side.`,
      show`The band widens in eight more steps of three frames, one step for each block (each block outlines in white), to frames 39 to 93.``100%`((s) => {
        for (let k = 2; k <= H.settings.head_blocks + 1; k++) {
          const box = row.blocks[k - 2]!.submobjects[0]!;
          s.play(
            box.animate.setStroke(INK, { width: 2.5, opacity: 1 }),
            m.Transform(bandRect, band(k)),
            m.ChangeDecimalToValue(count, k),
            m.ChangeDecimalToValue(lo, FRAME - STEP * k),
            m.ChangeDecimalToValue(hi, FRAME + STEP * k),
            { runTime: 0.6 },
          );
        }
      }),
      say`That is about a third of a second each way.`,

      paragraph`The gradient of the frame's output measures the real pull of each input frame: zero outside the twenty-seven frames on each side, and largest near the frame.`({
        sources: [NOTES, DATA, TRACE],
      }),
      say`The gradient of the frame's output measures the real pull of each input frame.`,
      show`A white curve of the real pull of each input frame draws over the band, from frame 39 to frame 93.``100%`((s) => {
        const points: m.Point[] = [];
        for (let f = first; f <= last; f++) points.push(pullPoint(f));
        curve = m.VMobject().setPointsAsCorners(points).setStroke(INK, { width: 3, opacity: 1 });
        const tag = label(`pull on frame ${FRAME}`, DIM).moveTo([stripX(strip, last + 1) + 0.25, (pull.bottom + pull.top) / 2], { alignedEdge: m.LEFT });
        s.play(m.FadeIn(tag));
        s.play(m.Create(curve), { runTime: 2.5 });
      }),
      say`It is zero outside these frames, and most of it comes from nine frames before to six frames after.`,
      show`The part of the curve above a tenth of its peak, frames 57 to 72, fills in white.``30%`((s) => {
        const peak = Math.max(...H.curves.reach);
        const core: number[] = [];
        for (let f = first; f <= last; f++) if ((H.curves.reach[f] ?? 0) > peak / 10) core.push(f);
        const top = core.map(pullPoint);
        const fill = m
          .Polygon([top[0]![0], pull.bottom], ...top, [top[top.length - 1]![0], pull.bottom])
          .setStroke(INK, { width: 0 })
          .setFill(INK, { opacity: 0.85 });
        s.play(m.FadeIn(fill));
        s.bringToFront(curve);
      }),
    ];
  },
});
