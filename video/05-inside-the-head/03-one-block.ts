import { AulaChapter, m, say, show } from "@beff/aula";

import { channelColumn, DIM, FAINT, H, INK, label, paragraph, trunkRow, type TrunkRow } from "./kit.ts";

const NOTES = "05-inside-the-head/notes.md";
const DATA = "05-inside-the-head/head.json";
const MODEL = "../src/aula_voice/model.py";

export default AulaChapter({
  id: "one-block",
  heading: say`Inside one block`,
  metaphor: "the white channel column passes through the stations of one block, left to right, and comes out a little changed",
  camera: "breathe",
  timeline: () => {
    const B = H.block;
    // One scale for each set of columns that the pictures compare (Pictures 5).
    const TRUNK = 3.0; // input, projection, change, output (channel 191 of the input and output is longer: cut)
    const NORM = 2.4; // depthwise and layer norm
    const INNER = 4.8; // the 768 values before and after the GELU
    const HW = 1.0; // half width of a 256 column of the trunk
    const HW_N = 0.8; // half width of the depthwise and layer norm column
    const HW_IN = 0.9; // half width of the 768 column
    const LO = -1.75; // the 256 columns
    const TOP = 1.85;
    const LO_IN = -1.9; // the 768 column is taller
    const TOP_IN = 1.45; // and leaves room for its count over it
    const XI = -5.65; // input (and output) of block 1
    const XN = -2.1; // depthwise, layer norm
    const XE = 0.6; // the 768 values
    const XP = 3.8; // projection, change
    const TAG_Y = 2.2;
    const SPAN_Y = 2.85;
    const tag = (text: string, x: number, y = TAG_Y, color: m.Color = DIM): m.Mobject => label(text, color).moveTo([x, y]);
    // The tags of the input and output column start at the left edge of the frame.
    const leftTag = (text: string): m.Mobject => label(text, DIM).moveTo([-6.7, TAG_Y], { alignedEdge: m.LEFT });

    // The ticks of a column by row (undefined where the tick is too short to draw).
    const byRow = (col: m.Mobject, n: number, bottom: number, top: number): (m.Mobject | undefined)[] => {
      const out: (m.Mobject | undefined)[] = new Array(n).fill(undefined);
      const step = (top - bottom) / n;
      for (const t of col.submobjects.slice(1)) out[Math.round((top - t.getCenter()[1]) / step - 0.5)] = t;
      return out;
    };
    // Each tick of `from` turns into the tick of the same row of `to`.
    const morph = (s: m.Scene, from: m.Mobject, to: m.Mobject, n: number, bottom: number, top: number, runTime = 1): void => {
      const a = byRow(from, n, bottom, top);
      const b = byRow(to, n, bottom, top);
      const x = to.submobjects[0].getCenter()[0];
      const step = (top - bottom) / n;
      const anims: m.Animation[] = [m.Transform(from.submobjects[0], to.submobjects[0])];
      const grown: m.Mobject[] = [];
      for (let i = 0; i < n; i++) {
        const y = top - (i + 0.5) * step;
        const ta = a[i];
        const tb = b[i];
        if (ta && tb) anims.push(m.Transform(ta, tb));
        else if (ta) anims.push(m.Transform(ta, m.Line([x, y], [x + 0.001, y]).setStroke(INK, { width: 1, opacity: 0 })));
        else if (tb) {
          anims.push(m.GrowFromPoint(tb, [x, y]));
          grown.push(tb);
        }
      }
      s.play(...anims, { runTime });
      s.remove(from, ...from.submobjects, ...grown);
      s.add(to);
    };

    // The channel of the one-channel picture: its seven products add up to its depthwise value (this
    // channel has a bias of about zero).
    const CH = 230;
    const rowY = (i: number): number => TOP - (i + 0.5) * ((TOP - LO) / 256);
    const ins = B.input_neighbours.map((row) => row[CH]);
    const ws = B.depthwise_weight[CH];
    const products = ins.map((v, k) => v * ws[k]);
    const sum = products.reduce((p, q) => p + q, 0);

    // The one channel longer than the scale of the trunk: its tick is cut, and its value is written.
    const BIG = 191;
    const cut = (v: number): m.Mobject => label(`${v.toFixed(2)} (cut)`, DIM).moveTo([XI + HW + 0.1, TOP - (BIG + 0.5) * ((TOP - LO) / 256)], { alignedEdge: m.LEFT });
    let cutTag: m.Mobject;
    let firstBox: m.Mobject;
    let lastBox: m.Mobject;
    let spanLine: m.Mobject;
    let row: TrunkRow;
    let inputCol: m.Mobject;
    let inputTag: m.Mobject;
    let panel: m.Mobject;
    let mark: m.Mobject;
    let depthCol: m.Mobject;
    // The panel of the one-channel picture.
    const VY = 0.75; // values: baseline and scale
    const WY = -1.0; // weights
    const PY = -1.5; // the products stack from here
    const SV = 5;
    const SW = 2.5;
    const SP = 15;
    const kx = (k: number): number => -0.7 + k * 0.72;
    const SX = 4.4; // where the products add up
    const PANEL_TAG_X = -1.0;
    const base = (y: number, x1 = kx(6) + 0.3): m.Mobject => m.Line([kx(0) - 0.2, y], [x1, y]).setStroke(FAINT, { width: 1.5, opacity: 1 });
    let sumDot: m.Mobject;
    let normCol: m.Mobject;
    let normTag: m.Mobject;
    let innerCol: m.Mobject;
    let innerTag: m.Mobject;
    let countTag: m.Mobject;
    let projCol: m.Mobject;
    let projTag: m.Mobject;

    return [
      paragraph`The trunk of the head runs from the first layer to the output layer, and its middle is a stack of eight ConvNeXt blocks.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`The trunk of the head runs from the first layer to the output layer.`,
      show`A grey span appears along the top, from a grey "first layer" box at the left to a grey "output layer" box at the right.``40%`((s) => {
        row = trunkRow(SPAN_Y);
        firstBox = row.first;
        lastBox = row.last;
        spanLine = m.Line([row.span[0], SPAN_Y], [row.span[1], SPAN_Y]).setStroke(DIM, { width: 2, opacity: 1 });
        s.play(m.FadeIn(firstBox), m.FadeIn(lastBox));
        s.play(m.Create(spanLine));
      }),
      say`Its middle is a stack of eight ConvNeXt blocks, each on the two hundred fifty-six channels.`,
      show`A grey row of eight small blocks fills the middle of the span, the first one outlined in white; the white channel column of frame 66 (the real input of block 1) stands below the first layer box.``40%`((s) => {
        const { blocks, links, xs } = row;
        const outline = m
          .Rectangle({ width: 0.85, height: 0.6 })
          .setStroke(INK, { width: 3, opacity: 1 })
          .moveTo([xs[0], SPAN_Y]);
        s.play(m.ReplacementTransform(spanLine, m.VGroup(...links)), m.LaggedStart(...blocks.map((b) => m.FadeIn(b)), { lagRatio: 0.1 }));
        s.play(m.Create(outline));
        inputCol = channelColumn(B.input, XI, LO, TOP, TRUNK, INK, HW);
        inputTag = leftTag(`input · frame ${B.frame}`);
        cutTag = cut(B.input[BIG]);
        s.play(m.FadeIn(inputCol), m.FadeIn(inputTag), m.FadeIn(cutTag));
      }),

      paragraph`The first step of a block is a depthwise convolution, in which each channel mixes only its own seven frames.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`The first step of a block is a depthwise convolution,`,
      show`One channel opens to the right: its seven real values over frames 63 to 69 as white dots.``60%`((s) => {
        mark = m
          .Rectangle({ width: 2 * HW + 0.1, height: 0.1 })
          .setStroke(INK, { width: 2, opacity: 1 })
          .moveTo([XI, rowY(CH)]);
        const frame = m
          .Rectangle({ width: 8.6, height: 3.65 })
          .setStroke(FAINT, { width: 2, opacity: 1 })
          .moveTo([1.85, -0.08]);
        const title = label(`channel ${CH} · frames ${B.frame - 3} to ${B.frame + 3}`, INK).moveTo([1.85, 1.4]);
        const valuesTag = label("values", DIM).moveTo([PANEL_TAG_X, VY], { alignedEdge: m.RIGHT });
        const frames = m.VGroup(...ins.map((_, k) => label(`${B.frame - 3 + k}`, k === 3 ? INK : DIM).moveTo([kx(k), VY - 0.85])));
        const dots = m.VGroup(...ins.map((v, k) => m.Dot([kx(k), VY + v * SV], { radius: 0.07, color: INK })));
        const vBase = base(VY);
        s.play(m.Create(mark), m.TransformFromCopy(mark, frame), m.FadeIn(title));
        s.play(m.FadeIn(valuesTag), m.Create(vBase), m.FadeIn(frames), m.LaggedStart(...dots.submobjects.map((d) => m.FadeIn(d)), { lagRatio: 0.15 }));
        panel = m.VGroup(mark, frame, title, valuesTag, frames, dots, vBase);
      }),
      say`in which each channel looks only at itself, seven frames wide.`,
      show`The seven real kernel weights of the channel grow as thin white bars under the values; their products with the values stack end to end at the right into one white dot. ``70%`((s) => {
        const weightsTag = label("weights", DIM).moveTo([PANEL_TAG_X, WY], { alignedEdge: m.RIGHT });
        const bars = m.VGroup(...ws.map((w, k) => m.Line([kx(k), WY], [kx(k), WY + w * SW]).setStroke(INK, { width: 3, opacity: 1 })));
        const wBase = base(WY);
        s.play(m.FadeIn(weightsTag), m.Create(wBase), m.LaggedStart(...bars.submobjects.map((b, k) => m.GrowFromPoint(b, [kx(k), WY])), { lagRatio: 0.15 }));
        // The products stack end to end: their sum.
        let y = PY;
        const stacked = products.map((p) => {
          const line = m.Line([SX, y], [SX, y + p * SP]).setStroke(INK, { width: 5, opacity: 1 });
          y += p * SP;
          return line;
        });
        const productsTag = label("products", DIM).moveTo([SX + 0.25, PY], { alignedEdge: m.LEFT });
        const prods = bars.submobjects.map((b) => b.copy());
        s.play(...prods.map((b, k) => m.Transform(b, stacked[k]!)), m.FadeIn(productsTag), { runTime: 1.2 });
        sumDot = m.Dot([SX, PY + sum * SP], { radius: 0.08, color: INK });
        s.play(m.ReplacementTransform(m.VGroup(...prods), sumDot));
        panel = m.VGroup(panel, weightsTag, bars, wBase, productsTag);
      }),

      paragraph`A layer norm shifts and scales the two hundred fifty-six values to one common scale.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`A layer norm then shifts and scales the two hundred fifty-six values to one common scale.`,
      show`The panel leaves, and the dot flies to its row in a short white column (the real output of the depthwise step), which stretches into a longer column (the real output of the layer norm).``50%`((s) => {
        // The dot goes back to its row, in the column of all the depthwise values.
        depthCol = channelColumn(B.depthwise, XN, LO, TOP, NORM, INK, HW_N);
        const len = (B.depthwise[CH] / NORM) * HW_N;
        s.play(
          m.FadeOut(panel),
          m.FadeIn(depthCol),
          sumDot.animate.moveTo([XN + len, rowY(CH)]).setOpacity(0),
          { runTime: 1.2 },
        );
        s.remove(sumDot);
        normCol = channelColumn(B.normed, XN, LO, TOP, NORM, INK, HW_N);
        const lnTag = tag("layer norm", XN);
        morph(s, depthCol, normCol, 256, LO, TOP, 1.5);
        s.play(m.FadeIn(lnTag), { runTime: 0.5 });
        normTag = lnTag;
      }),

      paragraph`A linear layer expands the column to seven hundred sixty-eight values, and a GELU keeps mostly the positive ones.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`Next, a linear layer expands the column to seven hundred sixty-eight values.`,
      show`A taller white column of 768 ticks (the real output of the linear layer, long ticks on both sides) grows to the right of the normed column.``50%`((s) => {
        innerCol = channelColumn(B.inner, XE, LO_IN, TOP_IN, INNER, INK, HW_IN);
        innerTag = tag("linear · 768", XE);
        s.play(m.TransformFromCopy(normCol, innerCol), m.FadeIn(innerTag), { runTime: 1.5 });
      }),
      say`A GELU keeps the positive values and pushes the negative ones close to zero. So only seventeen percent stay above one hundredth.`,
      show`The left (negative) ticks of the 768 column shrink to near zero (the real values after the GELU), and the ticks at or below 0.01 turn grey; the white ticks that stay are the 17 percent.``50%`((s) => {
        const after = channelColumn(B.expanded, XE, LO_IN, TOP_IN, INNER, INK, HW_IN);
        const geluTag = tag("after GELU", XE);
        morph(s, innerCol, after, 768, LO_IN, TOP_IN, 1.5);
        innerCol = after;
        s.play(m.ReplacementTransform(innerTag, geluTag), { runTime: 0.5 });
        innerTag = geluTag;
        const rows = byRow(after, 768, LO_IN, TOP_IN);
        const grey = rows.filter((t, i): t is m.Mobject => t !== undefined && B.expanded[i] <= 0.01);
        const white = rows.filter((t, i): t is m.Mobject => t !== undefined && B.expanded[i] > 0.01);
        const kept = B.expanded.filter((v) => v > 0.01).length;
        countTag = tag(`${kept} of 768 above 0.01`, XE, TOP_IN + 0.3, INK);
        s.play(
          ...grey.map((t) => t.animate.setStroke(DIM, { width: 0.6, opacity: 0.45 })),
          ...white.map((t) => t.animate.setStroke(INK, { width: 2, opacity: 1 })),
          m.FadeIn(countTag),
          { runTime: 1.2 },
        );
      }),

      paragraph`A second linear layer projects the values back to two hundred fifty-six channels, and mixes the channels within one frame.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`A second linear layer projects them back to two hundred fifty-six channels. This step mixes the channels within one frame.`,
      show`The 768 column funnels into a new white column of 256 ticks (the real output of the projection).``50%`((s) => {
        projCol = channelColumn(B.projected, XP, LO, TOP, TRUNK, INK, HW);
        projTag = tag("linear · 256", XP);
        s.play(m.TransformFromCopy(innerCol, projCol), m.FadeIn(projTag), { runTime: 1.8 });
      }),

      paragraph`Each channel is scaled by its own learned gamma, and the block adds this small change to its input.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`The block then multiplies each channel of the result by its own learned scale, gamma.`,
      show`The projected column shrinks, channel by channel, into a short column (the real change: gamma times the projection).``50%`((s) => {
        const changeCol = channelColumn(B.change, XP, LO, TOP, TRUNK, INK, HW);
        const changeTag = tag("× gamma: the change", XP);
        s.play(m.ReplacementTransform(projTag, changeTag), { runTime: 0.5 });
        morph(s, projCol, changeCol, 256, LO, TOP, 1.5);
        projCol = changeCol;
        projTag = changeTag;
      }),
      say`The block adds this change to its input.`,
      show`The change column slides back onto the input column at the left, which becomes the real output of block 1.``100%`((s) => {
        // Each tick of the change moves to the tip of the input tick of its channel.
        const changeRows = byRow(projCol, 256, LO, TOP);
        const moves: m.Animation[] = [];
        changeRows.forEach((t, i) => {
          if (!t) return;
          const a = (B.input[i] / TRUNK) * HW;
          const a0 = Math.max(-HW, Math.min(HW, a));
          const d = Math.max(-HW, Math.min(HW, a + (B.change[i] / TRUNK) * HW)) - a0;
          moves.push(m.Transform(t, m.Line([XI + a0, rowY(i)], [XI + a0 + d, rowY(i)]).setStroke(INK, { width: 2.5, opacity: 1 })));
        });
        s.play(
          ...moves,
          m.FadeOut(projCol.submobjects[0]),
          m.FadeOut(projTag),
          m.FadeOut(normCol),
          m.FadeOut(normTag),
          m.FadeOut(innerCol),
          m.FadeOut(innerTag),
          m.FadeOut(countTag),
          { runTime: 1.4 },
        );
        const outputCol = channelColumn(B.output, XI, LO, TOP, TRUNK, INK, HW);
        const outputTag = leftTag("output of block 1");
        s.remove(projCol, ...projCol.submobjects);
        s.add(...changeRows.filter((t): t is m.Mobject => t !== undefined));
        morph(s, inputCol, outputCol, 256, LO, TOP, 1);
        s.remove(...changeRows.filter((t): t is m.Mobject => t !== undefined));
        s.play(m.ReplacementTransform(inputTag, outputTag), m.ReplacementTransform(cutTag, cut(B.output[BIG])), { runTime: 0.4 });
      }),
      say`For our frame, the change is about one fifth as long as the input.`,
      show`Two white bars at the right compare the lengths of the change, 1.36, and of the input, 7.32, on one scale.``40%`((s) => {
        // The lengths of the two columns of 256 values, on one scale.
        const norm = (v: readonly number[]): number => Math.sqrt(v.reduce((p, q) => p + q * q, 0));
        const lenIn = norm(B.input);
        const lenCh = norm(B.change);
        const UNIT = 3.2 / lenIn;
        const x0 = XN - 0.8;
        const bar = (len: number, y: number): m.Mobject =>
          m.Rectangle({ width: len * UNIT, height: 0.14 }).setStroke(INK, { width: 1, opacity: 1 }).setFill(INK, { opacity: 1 }).moveTo([x0 + (len * UNIT) / 2, y]);
        const bars = m.VGroup(
          bar(lenCh, 0.5),
          label(`change ${lenCh.toFixed(2)}`, DIM).moveTo([x0 + lenCh * UNIT + 0.25, 0.5], { alignedEdge: m.LEFT }),
          bar(lenIn, -0.1),
          label(`input ${lenIn.toFixed(2)}`, DIM).moveTo([x0 + lenIn * UNIT + 0.25, -0.1], { alignedEdge: m.LEFT }),
        );
        s.play(m.FadeIn(bars), { runTime: 1 });
      }),
    ];
  },
});
