import { AulaChapter, m, say, show } from "@beff/aula";

import { binAxis, binX, DIM, FAINT, H, hann, hannHump, label, LEVEL, paragraph, sampleTrace, WAVE, type Box } from "./kit.ts";

const NOTES = "05-inside-the-head/notes.md";
const DATA = "05-inside-the-head/head.json";
const MODEL = "../src/aula_voice/model.py";
const CONFIG = "../src/aula_voice/config.py";

export default AulaChapter({
  id: "back-to-samples",
  heading: say`Bins back to samples`,
  metaphor: "window-shaped tiles of samples that overlap by half and add into one strip of wave",
  camera: "off",
  timeline: () => {
    // One picture for paragraphs 1 to 3: the samples of frames 65 to 67 on one time axis, 0.01 unit a sample.
    const [f65, f66, f67] = H.istft.frames as [(typeof H.istft.frames)[0], (typeof H.istft.frames)[0], (typeof H.istft.frames)[0]];
    const first = f65.start;
    const sx = (sample: number): number => -6 + (sample - first) * 0.01;
    /** One sample scale for every row of the picture (Pictures 5). */
    const SCALE = 0.38;
    const HALF = 0.45;
    const ROW65 = 2.55;
    const ROW66 = 1.55;
    const ROW67 = 0.55;
    const OUT = -1.45;
    /** The y of the value `v` of the sum of the squared windows. */
    const envY = (v: number): number => -0.75 + 0.7 * v;
    const rowBox = (start: number, n: number, y: number): Box => ({ left: sx(start), right: sx(start + n - 1), bottom: y - HALF, top: y + HALF });
    const w = hann();
    const windowed = (f: typeof f65): number[] => f.frame_samples.map((v, n) => v * w[n]!);
    const binBox: Box = { left: -3, right: 3, bottom: 1.95, top: 3.15 };
    const MAG = Math.max(...H.output.vowel.magnitude);

    let axis: m.Mobject;
    let bars: m.Mobject;
    let binText: m.Mobject;
    let line66: m.Mobject;
    let text66: m.Mobject;
    let hump66: m.Mobject;
    let envCurve: m.Mobject;

    return [
      paragraph`An inverse FFT turns the three hundred and one complex bins of the frame into six hundred samples.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`The harmonic part and the aperiodic part add into three hundred and one complex bins for the frame.`,
      show`A row of 301 thin blue bars (the real magnitude of each bin of frame 66) stands over the bin axis at the top.``40%`((s) => {
        axis = binAxis(binBox, false);
        const mags = H.output.vowel.magnitude;
        bars = m.VGroup(
          ...mags.map((v, b) => {
            const x = binX(binBox, b);
            const h = Math.max(((binBox.top - binBox.bottom) * v) / MAG, 0.004);
            return m.Line([x, binBox.bottom], [x, binBox.bottom + h]).setStroke(LEVEL, { width: 1.6, opacity: 1 });
          }),
        );
        binText = m.VGroup(label("frame 66", DIM), label("301 bins, magnitude", LEVEL)).arrange(m.DOWN, { buff: 0.1 }).moveTo([-4.6, 2.45]);
        s.play(m.Create(axis), m.FadeIn(binText));
        s.play(m.LaggedStart(...bars.submobjects.map((b) => m.Create(b)), { lagRatio: 0.01, runTime: 1.5 }));
      }),
      say`An inverse FFT turns them into six hundred samples.`,
      show`The bars fold down into a green line of the real 600 samples of frame 66, in the middle row.``60%`((s) => {
        line66 = sampleTrace(f66.frame_samples, rowBox(f66.start, 600, ROW66), SCALE);
        text66 = m.VGroup(label("frame 66", DIM), label("600 samples", WAVE)).arrange(m.DOWN, { buff: 0.08 }).moveTo([-4.6, ROW66]);
        // Each bar folds onto its own stretch of the 600 samples; the stretches make the line.
        const box = rowBox(f66.start, 600, ROW66);
        const n = bars.submobjects.length;
        const pieces = bars.submobjects.map((_, b) => {
          const a = Math.floor((b * 599) / n);
          const z = Math.floor(((b + 1) * 599) / n);
          const part = f66.frame_samples.slice(a, z + 1);
          return sampleTrace(part, { ...box, left: sx(f66.start + a), right: sx(f66.start + z) }, SCALE);
        });
        s.play(m.Transform(bars, m.VGroup(...pieces), { runTime: 1.6 }), m.FadeOut(axis, binText), m.FadeIn(text66));
        s.remove(bars);
        s.add(line66);
      }),

      paragraph`A Hann window fades each frame to zero at both ends, and with a hop of three hundred, each sample of sound is the sum of two windowed frames.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`A Hann window then fades the samples to zero at both ends.`,
      show`A grey Hann hump appears over the green line, and the line takes its shape (the real samples times the window).``50%`((s) => {
        const box = rowBox(f66.start, 600, ROW66);
        hump66 = hannHump({ ...box, bottom: ROW66 });
        s.play(m.Create(hump66));
        s.play(m.Transform(line66, sampleTrace(windowed(f66), box, SCALE)));
      }),
      say`The frames before and after do the same, three hundred samples apart. So each sample of sound is the sum of two windowed frames.`,
      show`The windowed green lines of frames 65 and 67 (real) slide in, one row above and one row below, each shifted by half a window; grey lines join the overlapping halves.``100%`((s) => {
        const line65 = sampleTrace(windowed(f65), rowBox(f65.start, 600, ROW65), SCALE);
        const line67 = sampleTrace(windowed(f67), rowBox(f67.start, 600, ROW67), SCALE);
        const text65 = label("frame 65", DIM).moveTo([0.9, ROW65]);
        const text67 = label("frame 67", DIM).moveTo([-0.9, ROW67]);
        const half = 300 * 0.01;
        s.play(m.FadeIn(line65, text65, { shift: [half, 0] }), m.FadeIn(line67, text67, { shift: [-half, 0] }));
        const joins = [sx(f66.start), sx(f67.start), sx(f66.start + 600)].map((x) =>
          m.DashedVMobject(m.Line([x, ROW65 + HALF], [x, ROW67 - HALF]), { numDashes: 18 }).setStroke(DIM, { width: 1.5, opacity: 0.8 }),
        );
        s.play(m.LaggedStart(...joins.map((j) => m.Create(j)), { lagRatio: 0.3 }));
        s.wait(0.5);
      }),

      paragraph`The head divides the sum by the sum of the squared windows, and keeps the three hundred samples of the frame.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`The sum of the squared windows swings between one half and one along the frame.`,
      show`A grey curve of the real sum of the squared windows (0.5 to 1.0) draws under the middle half of frame 66.``40%`((s) => {
        const env = H.istft.envelope;
        const y = envY;
        const x = (i: number): number => sx(H.istft.output_start + i);
        const curve = m.VMobject().setPointsAsCorners(env.map((v, i): m.Point => [x(i), y(v)])).setStroke(DIM, { width: 3, opacity: 1 });
        envCurve = curve;
        const left = x(0) - 0.2;
        const ticks = m.VGroup(
          m.DashedVMobject(m.Line([x(0), y(1)], [x(env.length - 1), y(1)]), { numDashes: 20 }).setStroke(FAINT, { width: 1.5, opacity: 1 }),
          m.DashedVMobject(m.Line([x(0), y(0.5)], [x(env.length - 1), y(0.5)]), { numDashes: 20 }).setStroke(FAINT, { width: 1.5, opacity: 1 }),
          label("1", DIM).moveTo([left, y(1)]),
          label("0.5", DIM).moveTo([left - 0.05, y(0.5)]),
          label("sum of squared windows", DIM).moveTo([-4.3, y(0.75)]),
        );
        s.play(m.FadeIn(ticks));
        s.play(m.Create(curve, { runTime: 1.5 }));
      }),
      say`The head divides by it, and keeps the three hundred samples of the frame.`,
      show`Copies of the windowed halves that overlap under the middle half of frame 66 (frame 65 with frame 66, frame 66 with frame 67) drop to the bottom and merge into their real sum; a copy of the grey curve drops onto it, and the sum becomes the real 300 output samples of frame 66 (the sum divided by the curve).``100%`((s) => {
        const o = H.istft.output_start;
        const quarter = 150;
        const w65 = windowed(f65);
        const w66 = windowed(f66);
        const w67 = windowed(f67);
        // Each piece: the windowed samples of one frame over a quarter of the output, at its row and at the bottom.
        const piece = (values: number[], start: number, y: number): m.Mobject =>
          sampleTrace(values, { left: sx(start), right: sx(start + values.length - 1), bottom: y - HALF, top: y + HALF }, SCALE);
        const parts = [
          { values: w65.slice(o - f65.start, o - f65.start + quarter), start: o, y: ROW65 },
          { values: w66.slice(o - f66.start, o - f66.start + quarter), start: o, y: ROW66 },
          { values: w66.slice(o + quarter - f66.start, o + 2 * quarter - f66.start), start: o + quarter, y: ROW66 },
          { values: w67.slice(o + quarter - f67.start, o + 2 * quarter - f67.start), start: o + quarter, y: ROW67 },
        ];
        const copies = parts.map((p) => piece(p.values, p.start, p.y));
        const dropped = parts.map((p) => piece(p.values, p.start, OUT));
        // The real sum of each pair: the first half from frames 65 and 66, the second from frames 66 and 67.
        const sumLeft = parts[0]!.values.map((v, i) => v + parts[1]!.values[i]!);
        const sumRight = parts[2]!.values.map((v, i) => v + parts[3]!.values[i]!);
        const sumL = piece(sumLeft, o, OUT);
        const sumR = piece(sumRight, o + quarter, OUT);
        const out = H.istft.output;
        const outL = piece(out.slice(0, quarter), o, OUT);
        const outR = piece(out.slice(quarter - 1), o + quarter - 1, OUT);
        const text = label("300 output samples", WAVE).moveTo([-4.3, OUT]);
        // The copies fade as they leave their rows and fade in at the bottom: they do not cross the grey curve.
        s.add(...copies);
        s.play(...copies.map((c) => m.FadeOut(c, { shift: [0, -0.4] })), ...dropped.map((d) => m.FadeIn(d, { shift: [0, -0.4] })), m.FadeIn(text));
        s.play(
          m.Transform(dropped[0]!, sumL),
          m.Transform(dropped[1]!, sumL.copy()),
          m.Transform(dropped[2]!, sumR),
          m.Transform(dropped[3]!, sumR.copy()),
        );
        s.remove(...dropped);
        s.add(sumL, sumR);
        const divisor = envCurve.copy();
        s.play(divisor.animate.shift([0, OUT - envY(0.75)]));
        s.play(m.FadeOut(divisor), m.Transform(sumL, outL), m.Transform(sumR, outR));
        s.wait(0.5);
      }),

      paragraph`A window of six hundred samples holds the burst of a stop apart from the next vowel; a window of twelve hundred would hold both.`({
        sources: [NOTES, DATA, CONFIG],
      }),
      say`The window of six hundred samples spans twenty-five milliseconds.`,
      show`The rows leave; a green line of the real wave around the t of "steps", frames 80 to 94, fills the middle, and a grey Hann hump sits on frame 86, the burst.``40%`((s) => {
        s.play(...s.getTopLevelMobjects().map((o) => m.FadeOut(o)));
        const stop = H.stop;
        const n = stop.samples.length;
        const tx = (sample: number): number => -6 + ((sample - stop.start) * 12) / n;
        const box: Box = { left: tx(stop.start), right: tx(stop.start + n - 1), bottom: -0.7, top: 1.7 };
        const wave = sampleTrace(stop.samples, box, SCALE, WAVE, 1.5);
        const axisLine = m.Line([-6, -1.0], [6, -1.0]).setStroke(DIM, { width: 2, opacity: 1 });
        const ends = m.VGroup(label("frame 80", DIM).moveTo([-6 + 0.45, -1.3]), label("frame 94", DIM).moveTo([6 - 0.45, -1.3]));
        const t = H.frames.t;
        const burstHump = hannHump({ left: tx(t * 300 - 150), right: tx(t * 300 + 450), bottom: -0.7, top: 2.1 });
        const burstText = label(`frame ${t}: burst of t`, DIM).moveTo([tx(t * 300 + 150), -1.3]);
        const size = label("600 samples, 25 ms", DIM);
        size.moveTo([tx(t * 300 - 150) - size.width / 2 - 0.1, 1.8]);
        s.play(m.FadeIn(wave, axisLine, ends));
        s.play(m.Create(burstHump), m.FadeIn(burstText, size));
      }),
      say`The burst of the t in "steps" gets a window of its own, and the vowel starts in a later one.`,
      show`A second grey hump appears on frame 88, where the vowel starts.``30%`((s) => {
        const v = H.frames.stop_vowel;
        const tx = (sample: number): number => -6 + ((sample - H.stop.start) * 12) / H.stop.samples.length;
        const hump = hannHump({ left: tx(v * 300 - 150), right: tx(v * 300 + 450), bottom: -0.7, top: 2.1 });
        const text = label(`frame ${v}: vowel`, DIM).moveTo([tx(v * 300 + 150), -1.7]);
        s.play(m.Create(hump), m.FadeIn(text));
      }),
      say`A window of twelve hundred samples would hold the burst and the vowel together.`,
      show`A dashed grey hump twice as wide (1,200 samples, 50 ms), centred on frame 87, covers both the burst and the start of the vowel.``40%`((s) => {
        const c = (H.frames.t + H.frames.stop_vowel) / 2;
        const tx = (sample: number): number => -6 + ((sample - H.stop.start) * 12) / H.stop.samples.length;
        const wide = m.DashedVMobject(hannHump({ left: tx(c * 300 - 450), right: tx(c * 300 + 750), bottom: -0.7, top: 2.1 }), { numDashes: 40 });
        const text = label("1,200 samples, 50 ms", DIM).moveTo([tx(c * 300 + 150), 2.45]);
        s.play(m.Create(wide), m.FadeIn(text));
      }),
    ];
  },
});
