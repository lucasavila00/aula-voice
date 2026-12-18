import { AulaChapter, m, say, show } from "@beff/aula";

import {
  binAxis,
  binCurve,
  binX,
  type Box,
  channelColumn,
  DIM,
  frameMarker,
  frameStrip,
  H,
  hzX,
  INK,
  label,
  paragraph,
  PITCH,
  sampleTrace,
} from "./kit.ts";

const NOTES = "05-inside-the-head/notes.md";
const DATA = "05-inside-the-head/head.json";
const MODEL = "../src/aula_voice/model.py";
const CONFIG = "../src/aula_voice/config.py";

export default AulaChapter({
  id: "the-source",
  heading: say`The source joins`,
  metaphor: "the pitch of the frame grows a comb of harmonics on the frequency axis, and the comb is poured into the channel column",
  camera: "drift",
  timeline: () => {
    // The small strip, the source line, the bin axis with its three rows, and the columns.
    const strip: Box = { left: -6.6, right: -4.4, bottom: 1.75, top: 2.45 };
    const trace: Box = { left: -3.6, right: 3.0, bottom: 1.8, top: 2.75 };
    const bins: Box = { left: -5.6, right: 2.8, bottom: -0.65, top: 1.3 };
    const cosBox: Box = { ...bins, bottom: -1.75, top: -1.3 };
    const sinBox: Box = { ...bins, bottom: -2.45, top: -2.0 };
    const LO = -1.1; // just under the floor of the scaled log magnitude (about -1.04)
    const HI = 1.7; // just over its peaks (about 1.62)
    const lm = H.source.feature_log_magnitude;
    const yOf = (v: number): number => bins.bottom + ((bins.top - bins.bottom) * (Math.max(LO, Math.min(HI, v)) - LO)) / (HI - LO);
    // The peaks of the source: the local maxima of the log magnitude above its floor, found from the data.
    const peaks: number[] = [];
    for (let b = 1; b < lm.length - 1; b++) {
      const v = lm[b]!;
      if (v > lm[b - 1]! && v >= lm[b + 1]! && v > -0.5) peaks.push(b);
    }
    // The columns: one scale for the source channels, the input layer and their sum; one after the layer norm.
    const colBottom = -3.3;
    const colTop = 2.4;
    const amberX = 4.35; // where the funnel pours the source channels
    const midX = 0; // the sum, in the centre of the last paragraph
    const SCALE = 15;
    const NORM_SCALE = 1.5;
    const HALF = 0.45; // the half width of a column (channelColumn's default)
    const sum = H.input.embedded.map((v, i) => v + H.input.source_in[i]!);
    const scaleTag = (value: number, x: number): m.Mobject => label(`tick width ±${value}`, DIM, 18).moveTo([x, colBottom - 0.25]);
    /** A channel column with a small arrowhead at the edge of each tick that the scale cuts. */
    const column = (values: readonly number[], x: number, scale: number, color: m.Color): m.Mobject => {
      const step = (colTop - colBottom) / values.length;
      const marks: m.Mobject[] = [];
      values.forEach((v, i) => {
        if (Math.abs(v) <= scale) return;
        const y = colTop - (i + 0.5) * step;
        const sign = Math.sign(v);
        const edge = x + sign * HALF;
        marks.push(
          m
            .Polygon([edge, y + 0.07], [edge + sign * 0.12, y], [edge, y - 0.07])
            .setStroke(color, { width: 0, opacity: 0 })
            .setFill(color, { opacity: 1 }),
        );
      });
      // A display floor of 0.005 units (under a pixel) keeps all 256 ticks, so that two columns morph tick by tick.
      const floor = (0.005 * scale) / HALF;
      const shown = values.map((v) => (Math.abs(v) < floor ? (v < 0 ? -floor : floor) : v));
      return m.VGroup(channelColumn(shown, x, colBottom, colTop, scale, color, HALF), m.VGroup(...marks));
    };
    /** Morph column `a` into column `b`: the ticks transform, the cut marks fade out and in. */
    const morph = (a: m.Mobject, b: m.Mobject): m.Animation[] => [
      m.ReplacementTransform(a.submobjects[0]!, b.submobjects[0]!),
      m.FadeOut(a.submobjects[1]!),
      m.FadeIn(b.submobjects[1]!),
    ];

    let small: m.Mobject;
    let f0Tag: m.Mobject;
    let line: m.Mobject;
    let lineTag: m.Mobject;
    let axis: m.Mobject;
    let shade: m.Mobject;
    let bracket: m.Mobject;
    let curve: m.Mobject;
    let curveTag: m.Mobject;
    let bars: m.Mobject;
    let dots: m.Mobject;
    let binsTag: m.Mobject;
    let trig: m.Mobject;
    let amber: m.Mobject;
    let amberTag: m.Mobject;
    let linear: m.Mobject;
    let white: m.Mobject;
    let whiteTag: m.Mobject;
    let scale: m.Mobject;

    return [
      paragraph`From the pitch curve alone, the head builds a harmonic source: a sum of sines at whole multiples of F0.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`The pitch of this frame gives a fundamental frequency, F0, of two hundred and three hertz.`,
      show`An amber label "F0 = 203 Hz" rises at the upper left, out of a small copy of the marked frame.``25%`((s) => {
        const marker = frameMarker(strip);
        small = m.VGroup(frameStrip(strip), marker);
        const [x] = marker.getCenter();
        f0Tag = label(`F0 = ${Math.round(H.source.f0)} Hz`, PITCH, 22).moveTo([x + 0.3, strip.top + 0.38]);
        s.play(m.FadeIn(small));
        s.play(m.FadeIn(f0Tag, { shift: [0, 0.4], scale: 0.4 }));
      }),
      say`The head builds a source from the pitch curve alone. It sums sines at F0, two times F0, three times F0, and up.`,
      show`The real 600 samples of the source around frame 66 draw as an amber line across the upper middle.``100%`((s) => {
        line = sampleTrace(H.source.samples, trace, 2.7, PITCH, 1.5);
        lineTag = label(`source · frame ${H.source.frame}`, PITCH, 18).moveTo([4.6, (trace.top + trace.bottom) / 2]);
        s.play(m.FadeIn(lineTag));
        s.play(m.Create(line), { runTime: 3 });
      }),

      paragraph`The harmonics keep their full level up to two thousand five hundred hertz, then fade over one octave to zero at five thousand hertz.`({
        sources: [NOTES, MODEL, CONFIG],
      }),
      say`The harmonics keep their full level up to two thousand five hundred hertz.`,
      show`The bin axis appears under the source line, from 0 to 12 kHz, with its amber dashed line at 2.5 kHz.``30%`((s) => {
        // binAxis draws both edges; the faint 5 kHz line (its last part) waits for the next move.
        axis = binAxis(bins);
        const end = axis.submobjects[axis.submobjects.length - 1]!;
        axis.remove(end);
        s.play(m.FadeIn(axis));
        axis.add(end);
        end.setOpacity(0);
      }),
      say`Above that edge they fade over one octave, and at five thousand hertz they stop.`,
      show`The faint amber line at 5 kHz appears, and the band between the two lines fills with a faint amber shade that fades to the right.``40%`((s) => {
        const end = axis.submobjects[axis.submobjects.length - 1]!;
        const a = hzX(bins, H.settings.harmonic_limit_hz);
        const b = hzX(bins, H.settings.fade_end_hz);
        const n = 24;
        const strips: m.Mobject[] = [];
        for (let i = 0; i < n; i++) {
          // The raised-cosine fade of the harmonics, from 1 at the limit to 0 at the end.
          const level = 0.5 + 0.5 * Math.cos((Math.PI * (i + 0.5)) / n);
          strips.push(
            m
              .Rectangle({ width: (b - a) / n, height: bins.top - bins.bottom })
              .setStroke(PITCH, { width: 0, opacity: 0 })
              .setFill(PITCH, { opacity: 0.28 * level })
              .moveTo([a + ((b - a) * (i + 0.5)) / n, (bins.top + bins.bottom) / 2]),
          );
        }
        shade = m.VGroup(...strips);
        s.play(end.animate.setStroke(PITCH, { width: 1.5, opacity: 0.4 }));
        s.play(m.FadeIn(shade, { shift: [0.3, 0] }), { runTime: 1.5 });
      }),

      paragraph`An STFT splits a window of six hundred source samples into frequencies.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`An STFT, a short-time Fourier transform, takes a window of six hundred source samples around the frame.`,
      show`A grey bracket spans the whole amber source line: the 600 samples of the window of frame 66.``30%`((s) => {
        const brace = m.BraceBetweenPoints([trace.left, trace.bottom - 0.03], [trace.right, trace.bottom - 0.03], [0, -1], { color: DIM });
        const tag = label(`window · ${H.source.samples.length} samples`, DIM, 16).moveTo([4.6, trace.bottom - 0.2]);
        bracket = m.VGroup(brace, tag);
        s.play(m.FadeIn(brace), m.FadeIn(tag));
      }),
      say`It splits these samples into frequencies.`,
      show`The grey bracket leaves, the amber source line fades, and the amber curve of the source's log magnitude (real, 301 bins) draws over the bin axis from left to right.``100%`((s) => {
        s.play(m.FadeOut(bracket));
        s.play(m.FadeOut(line), m.FadeOut(lineTag));
        curve = binCurve(lm, bins, LO, HI, PITCH, 2.5);
        curveTag = label("log magnitude", PITCH, 16).moveTo([bins.left + 0.75, bins.top + 0.2]);
        s.play(m.FadeIn(curveTag));
        s.play(m.Create(curve), { runTime: 3 });
      }),

      paragraph`The STFT gives three hundred and one frequency bins, forty hertz apart, and the harmonics light every fifth bin.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`The STFT gives three hundred and one frequency bins, forty hertz apart.`,
      show`The amber curve becomes 301 thin amber bars, one for each bin, over the bin axis.``40%`((s) => {
        // One path for the 301 bars: up and down at each bin, along the floor between them.
        const comb: m.Point[] = [];
        lm.forEach((v, b) => {
          const x = binX(bins, b);
          comb.push([x, bins.bottom], [x, Math.max(yOf(v), bins.bottom + 0.02)], [x, bins.bottom]);
        });
        bars = m.VMobject().setPointsAsCorners(comb).setStroke(PITCH, { width: 1.2, opacity: 0.9 });
        binsTag = label(`${lm.length} bins · ${H.settings.bin_hz} Hz apart`, DIM, 16).moveTo([0, bins.top + 0.2]);
        s.play(m.ReplacementTransform(curve, bars), m.FadeIn(binsTag), { runTime: 1.5 });
      }),
      say`The harmonics light every fifth bin, and the source is empty above five thousand one hundred hertz.`,
      show`Small amber dots mark the tallest bars, one every fifth bin up to the 5 kHz line; right of it the bars lie flat on their floor.``40%`((s) => {
        dots = m.VGroup(...peaks.map((b) => m.Dot([binX(bins, b), yOf(lm[b]!) + 0.07], { radius: 0.035, color: PITCH })));
        s.play(m.LaggedStart(...dots.submobjects.map((d) => m.FadeIn(d, { scale: 0.3 })), { lagRatio: 0.15 }), { runTime: 2 });
      }),

      paragraph`Each bin gives three numbers, and a linear layer maps the nine hundred and three numbers to two hundred fifty-six channels.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`Each bin gives three numbers: its log magnitude, and the cosine and the sine of its phase.`,
      show`Two thin amber rows (the real cosine and sine of each bin) appear under the bars.``40%`((s) => {
        const cos = binCurve(H.source.feature_cos, cosBox, -1, 1, PITCH, 1);
        const sin = binCurve(H.source.feature_sin, sinBox, -1, 1, PITCH, 1);
        const cosTag = label("cos", PITCH, 16).moveTo([bins.left - 0.45, (cosBox.top + cosBox.bottom) / 2]);
        const sinTag = label("sin", PITCH, 16).moveTo([bins.left - 0.45, (sinBox.top + sinBox.bottom) / 2]);
        trig = m.VGroup(cos, sin, cosTag, sinTag);
        s.play(m.FadeIn(cosTag), m.Create(cos), { runTime: 1.5 });
        s.play(m.FadeIn(sinTag), m.Create(sin), { runTime: 1.5 });
      }),
      say`A linear layer maps these nine hundred and three numbers to two hundred fifty-six channels.`,
      show`The three amber rows funnel to the right into an amber column of 256 ticks (the real output of the linear layer).``50%`((s) => {
        amber = column(H.input.source_in, amberX, SCALE, PITCH);
        amberTag = label(`source · ${H.input.source_in.length}`, PITCH, 16).moveTo([amberX, colTop + 0.25]);
        linear = label(`${3 * lm.length} → ${H.input.source_in.length}`, DIM, 16).moveTo([3.4, -2.9]);
        scale = scaleTag(SCALE, amberX);
        s.play(m.FadeIn(linear));
        s.play(
          m.FadeOut(m.VGroup(bars, dots, trig, curveTag), { targetPosition: [amberX, (colTop + colBottom) / 2], scale: 0.15 }),
          m.FadeIn(amber, { scale: 0.3 }),
          m.FadeOut(axis, shade, binsTag, f0Tag),
          m.FadeIn(amberTag, scale),
          { runTime: 2 },
        );
      }),

      paragraph`The source channels add to the channels of the input layer, and a layer norm puts the sum on one scale.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`The head adds these channels to the output of the first layer.`,
      show`The amber column moves to the middle, and a white column (the real output of the input layer) slides in from the left beside it; the amber column slides onto it, and the two become one white column (the real sum).``60%`((s) => {
        const besideX = midX + 1.5;
        white = column(H.input.embedded, midX, SCALE, INK);
        whiteTag = label(`${H.input.embedded.length} channels`, INK, 16).moveTo([midX, colTop + 0.25]);
        s.play(
          m.FadeOut(linear),
          amber.animate.shift([besideX - amberX, 0]),
          m.FadeOut(amberTag),
          scale.animate.moveTo([midX + 0.75, colBottom - 0.25]),
          m.FadeIn(m.VGroup(white, whiteTag), { shift: [3.5, 0] }),
          { runTime: 1.5 },
        );
        s.play(amber.animate.shift([midX - besideX, 0]), { runTime: 1.2 });
        const total = column(sum, midX, SCALE, INK);
        s.play(m.FadeOut(amber), ...morph(white, total), scale.animate.moveTo([midX, colBottom - 0.25]));
        white = total;
      }),
      say`A layer norm then puts the sum on one scale.`,
      show`The white column shrinks in place to the real values after the layer norm, at the same ±15 scale, almost to its axis; then it widens in a zoom while the scale tag changes to ±1.5.``100%`((s) => {
        const small15 = column(H.input.block_input, midX, SCALE, INK);
        // The cut marks leave first, so that none floats while its tick shrinks.
        s.play(m.FadeOut(white.submobjects[1]!), { runTime: 0.3 });
        s.play(m.ReplacementTransform(white.submobjects[0]!, small15.submobjects[0]!), { runTime: 1.2 });
        s.remove(white.submobjects[1]!);
        s.wait(0.3);
        const normed = column(H.input.block_input, midX, NORM_SCALE, INK);
        const newScale = scaleTag(NORM_SCALE, midX);
        s.play(m.FadeOut(scale), { runTime: 0.3 });
        s.play(...morph(small15, normed), m.FadeIn(newScale), { runTime: 1.2 });
        white = normed;
        scale = newScale;
      }),
    ];
  },
});
