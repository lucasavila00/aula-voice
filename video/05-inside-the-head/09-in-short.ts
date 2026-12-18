import { AulaChapter, m, say, show } from "@beff/aula";

import {
  type Box,
  channelColumn,
  FRAME,
  frameMarker,
  frameStrip,
  H,
  hann,
  INK,
  LEVEL,
  paragraph,
  PHASE,
  phasorArrow,
  phasorDial,
  PITCH,
  sampleTrace,
  stripX,
  TOKEN,
  WAVE,
} from "./kit.ts";

const NOTES = "05-inside-the-head/notes.md";
const DATA = "05-inside-the-head/head.json";
const MODEL = "../src/aula_voice/model.py";

export default AulaChapter({
  id: "in-short",
  heading: say`In short`,
  metaphor: "three objects side by side, each playing its key motion once more: the frame strip with the channel column under it at the left, the phasor dial in the middle, and the windowed sample lines at the right",
  camera: "push-in",
  timeline: () => {
    // Left: the frame strip, and the channel column under frame 66.
    const strip: Box = { left: -6.5, right: -2.1, bottom: 1.3, top: 2.6 };
    const colX = (stripX(strip, FRAME) + stripX(strip, FRAME + 1)) / 2;
    const COL_BOTTOM = -3.5;
    const COL_TOP = 0.6;
    /** One scale for the white column and the amber source channels (before the layer norm). */
    const SUM_SCALE = 10;
    /** One scale for the channels after the layer norm and after block 8. */
    const BLOCK_SCALE = 2;
    /** A channel column of the kit, with full-opacity ticks wide enough to read at the size of the recap. */
    const column = (values: readonly number[], scale: number, color: m.Color, x = colX): m.Mobject => {
      const c = channelColumn(values, x, COL_BOTTOM, COL_TOP, scale, color, 0.6);
      c.submobjects.slice(1).forEach((tick) => tick.setStroke(color, { width: 1.6, opacity: 1 }));
      return c;
    };
    // Middle: the dial of bin 15 (the dial circle is length 1).
    const centre: m.Point = [0, -0.4];
    const U = 1.0;
    const ARC_R = 0.45;
    // Right: frames 65, 66 and 67 and the output on one time axis, one sample scale for all rows.
    const [f65, f66, f67] = H.istft.frames as [(typeof H.istft.frames)[0], (typeof H.istft.frames)[0], (typeof H.istft.frames)[0]];
    const T0 = f65.start;
    const T1 = f67.start + 600;
    const tx = (sample: number): number => 1.9 + ((sample - T0) * 4.5) / (T1 - T0);
    const SCALE = 0.46;
    const HALF = 0.55;
    const rowBox = (start: number, n: number, y: number): Box => ({ left: tx(start), right: tx(start + n - 1), bottom: y - HALF, top: y + HALF });
    const w = hann();
    const windowed = (f: typeof f66): number[] => f.frame_samples.map((v, n) => v * w[n]!);

    let band: m.Mobject;
    let channels: m.Mobject;

    return [
      paragraph`["recap"] One frame enters as one hundred ninety-five numbers, the source of its pitch joins its channels, and eight blocks change the channels while the field grows to twenty-seven frames on each side.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`One frame enters as one hundred ninety-five numbers, and the source of its pitch joins its channels.`,
      show`The frame strip with the white outline of frame 66 across the top; below it at the left, the violet input column turns into a white column, and the amber source column slides onto it.``50%`((s) => {
        const sentence = frameStrip(strip);
        band = frameMarker(strip);
        s.play(m.FadeIn(sentence), m.FadeIn(band), { runTime: 0.8 });
        const inputs = [...H.input.hidden[3]!, ...H.input.condition[3]!];
        const violet = column(inputs, 1, TOKEN);
        s.play(m.Create(violet), { runTime: 0.7 });
        const white = column(H.input.embedded, SUM_SCALE, INK);
        s.play(m.ReplacementTransform(violet, white), { runTime: 0.8 });
        const amber = column(H.input.source_in, SUM_SCALE, PITCH, colX + 1.4);
        s.play(m.TransformFromCopy(frameMarker(strip), amber), { runTime: 0.6 });
        s.play(amber.animate.shift([-1.4, 0]), { runTime: 0.8 });
        channels = column(H.input.block_input, BLOCK_SCALE, INK);
        s.play(m.FadeOut(amber), m.ReplacementTransform(white, channels), { runTime: 0.6 });
      }),
      say`Eight blocks change the channels a little at a time, and the output sees twenty-seven frames on each side.`,
      show`The white band on the strip widens from frame 66 to frames 39 to 93, while the white channel column changes into the real output of block 8.``60%`((s) => {
        const wide = frameMarker(strip, H.settings.field_first, H.settings.field_last + 1)
          .setStroke(INK, { width: 1.5, opacity: 0.7 })
          .setFill(INK, { opacity: 0.12 });
        const last = column(H.blocks.last_output, BLOCK_SCALE, INK);
        s.play(m.FadeIn(frameMarker(strip)), m.Transform(band, wide), m.ReplacementTransform(channels, last), { runTime: 2.5 });
      }),

      paragraph`["recap"] For each bin below the edge, the trunk turns the source phasor and sets its length; the inverse STFT turns the bins into three hundred samples.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`For each bin, the trunk turns the source phasor and sets its length.`,
      show`In the middle, the dial of bin 15: the amber arrow, the pink arc and the blue arrow appear in turn (the real values of frame 66).``50%`((s) => {
        const h = H.harmonic.this;
        s.play(m.Create(phasorDial(centre, U)), { runTime: 0.5 });
        s.play(m.GrowArrow(phasorArrow(centre, h.source_angle, U, PITCH)), { runTime: 0.5 });
        const arc = m.Arc({ radius: ARC_R, startAngle: h.source_angle, angle: h.trunk_angle, arcCenter: centre }).setStroke(PHASE, { width: 4, opacity: 1 });
        s.play(m.Create(arc), { runTime: 0.6 });
        s.play(m.GrowArrow(phasorArrow(centre, h.output_angle, h.magnitude * U, LEVEL)), { runTime: 0.6 });
      }),
      say`An inverse FFT, a Hann window and the overlap of two frames make three hundred samples of sound.`,
      show`At the right, three windowed green lines (frames 65, 66 and 67) overlap by half, and each half of frame 66 adds with its neighbour into the green line of the real output samples.``60%`((s) => {
        const ROWS = [2.1, 0.85, -0.4] as const;
        const OUT_Y = -2.3;
        const lines = [f65, f66, f67].map((f, i) => sampleTrace(windowed(f), rowBox(f.start, 600, ROWS[i]!), SCALE));
        const half = tx(f66.start) - tx(f65.start);
        s.play(m.Create(lines[1]!), m.FadeIn(lines[0]!, { shift: [half, 0] }), m.FadeIn(lines[2]!, { shift: [-half, 0] }), { runTime: 1 });
        /** The windowed samples [from, from + n) of frame `f` (row `i`), drawn where its line has them. */
        const piece = (f: typeof f65, i: number, from: number, n: number): m.Mobject =>
          sampleTrace(windowed(f).slice(from, from + n), rowBox(f.start + from, n, ROWS[i]!), SCALE);
        const start = H.istft.output_start;
        const n = H.istft.output.length / 2;
        const left = sampleTrace(H.istft.output.slice(0, n + 1), rowBox(start, n + 1, OUT_Y), SCALE);
        const right = sampleTrace(H.istft.output.slice(n), rowBox(start + n, n, OUT_Y), SCALE);
        const offset = start - f66.start; // the output starts 150 samples into frame 66
        s.play(m.TransformFromCopy(m.VGroup(piece(f65, 0, offset + 300, n + 1), piece(f66, 1, offset, n + 1)), left), { runTime: 1 });
        s.play(m.TransformFromCopy(m.VGroup(piece(f66, 1, offset + n, n), piece(f67, 2, offset + n - 300, n)), right), { runTime: 1 });
      }),
    ];
  },
});
