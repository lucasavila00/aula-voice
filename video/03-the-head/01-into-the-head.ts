import { defineChapter, m, say, show } from "@beff/aula";

import {
  DIM,
  ENERGY,
  FAINT,
  greyBox,
  INK,
  label,
  paragraph,
  PHASE,
  PITCH,
  TOKEN,
  VOICE,
  WAVE,
  sinePoints,
} from "./kit.ts";

const NOTES = "03-the-head/notes.md";
const MODEL = "../docs/model.md";
const CODE = "../src/aula_voice/model.py";
const ARCH = "../docs/arch/run-6-arm-23.md";
const BODY = "02-the-body/notes.md";

const N = 16; // schematic bins (stand for 601)
const LEFT = -5.0;
const RIGHT = 4.2;
const GRID_Y = 0.55;
const H = 1.35;

function xOf(i: number): number {
  return LEFT + ((i + 0.5) / N) * (RIGHT - LEFT);
}

function emptyBin(i: number): m.Mobject {
  const w = (RIGHT - LEFT) / N - 0.05;
  return m
    .Rectangle({ width: w, height: H })
    .setStroke(FAINT, { width: 1.5, opacity: 1 })
    .setFill(FAINT, { opacity: 0.12 })
    .moveTo([xOf(i), GRID_Y]);
}

function magBar(i: number, level: number, color: m.Color = ENERGY): m.Mobject {
  const w = (RIGHT - LEFT) / N - 0.08;
  const h = Math.max(0.2, H * level);
  return m
    .Rectangle({ width: w, height: h })
    .setStroke(color, { width: 1.5, opacity: 1 })
    .setFill(color, { opacity: 0.55 })
    .moveTo([xOf(i), GRID_Y - H / 2 + h / 2]);
}

function phaseTick(i: number, angle: number): m.Mobject {
  const cx = xOf(i);
  const cy = GRID_Y + H / 2 + 0.22;
  const len = 0.22;
  return m
    .Arrow([cx, cy], [cx + len * Math.cos(angle), cy + len * Math.sin(angle)], {
      buff: 0,
      color: PHASE,
      strokeWidth: 2.5,
      tipLength: 0.1,
    });
}

export default defineChapter({
  heading: "One frame through the head",
  metaphor:
    "one strip of body numbers becomes a row of frequency bins, then a short slice of wave that overlaps its neighbours.",
  camera: "off",
  rows: () => {
    let body: m.Mobject;
    let head: m.Mobject;
    let bins: m.Mobject;
    let bars: m.Mobject;
    let phases: m.Mobject;
    let windowBar: m.Mobject;
    let wave: m.Mobject;

    const levels = [0.35, 0.55, 0.85, 0.7, 0.45, 0.3, 0.55, 0.4, 0.25, 0.5, 0.65, 0.35, 0.2, 0.15, 0.1, 0.08];
    const angles = levels.map((_, i) => 0.4 + i * 0.55);

    return [
      paragraph`The head writes the wave one frame at a time. For each frame it gets a body vector of one hundred ninety-two numbers — the body input from frame transformer B — plus the three curves: pitch, voicing and energy. Follow one frame from those numbers out to a short slice of the wave.`({
        sources: [NOTES, CODE, MODEL, BODY],
      }),
      say`The head writes the wave one frame at a time.`,
      show`A grey head box grows at the centre.``25%`((s) => {
        head = m.VGroup(greyBox(0, 1.6, 2.6, 1.3, 0.4), label("head", INK, 28).moveTo([0, 1.6]));
        s.play(m.FadeIn(head));
      }),
      say`For each frame it gets a body vector of one hundred ninety-two numbers, plus pitch, voicing and energy.`,
      show`A violet strip of body input grows on the left. A grey arrow runs into the head. Three thin coloured ticks under the strip are named pitch, voicing and energy.``75%`((s) => {
        const strip = m.VGroup(
          ...Array.from({ length: 8 }, (_, i) =>
            m
              .Rectangle({ width: 0.28, height: 0.9 })
              .setStroke(TOKEN, { width: 1.5, opacity: 1 })
              .setFill(TOKEN, { opacity: 0.35 })
              .moveTo([-5.2 + i * 0.35, 1.6]),
          ),
        );
        const tag = label("192", TOKEN, 20).moveTo([-4.0, 2.35]);
        const ticks = m.VGroup(
          m.Line([-5.4, 0.95], [-2.6, 0.95]).setStroke(PITCH, { width: 3, opacity: 1 }),
          m.Line([-5.4, 0.55], [-2.6, 0.55]).setStroke(VOICE, { width: 3, opacity: 1 }),
          m.Line([-5.4, 0.15], [-2.6, 0.15]).setStroke(ENERGY, { width: 3, opacity: 1 }),
          label("pitch", PITCH, 16).moveTo([-6.35, 0.95]),
          label("voicing", VOICE, 16).moveTo([-6.35, 0.55]),
          label("energy", ENERGY, 16).moveTo([-6.35, 0.15]),
        );
        const into = m.Arrow([-2.3, 1.6], [-1.35, 1.6], {
          buff: 0,
          color: DIM,
          strokeWidth: 3,
          tipLength: 0.18,
        });
        body = m.VGroup(strip, tag, ticks, into);
        s.play(m.FadeIn(strip, tag, ticks));
        s.play(m.GrowArrow(into));
      }),
      say`Follow one frame from those numbers out to a short slice of the wave.`,

      paragraph`Inside the head that frame becomes a row of frequency bins — six hundred and one of them, twenty hertz apart from zero to twelve kilohertz. Each bin gets a magnitude and a phase: magnitude is how loud that band is, phase is the angle of its oscillation.`({
        sources: [NOTES, CODE, MODEL],
      }),
      say`Inside the head that frame becomes a row of frequency bins.`,
      show`The body strip and the head leave. An empty row of bins grows across the middle — a schematic stand-in for six hundred and one.``50%`((s) => {
        s.play(m.FadeOut(body, head));
        const cells = m.VGroup(...Array.from({ length: N }, (_, i) => emptyBin(i)));
        const title = label("601 bins · one frame", INK, 22).moveTo([0, GRID_Y + H / 2 + 0.7]);
        bins = m.VGroup(cells, title);
        s.play(m.FadeIn(cells, title));
      }),
      say`There are six hundred and one bins, twenty hertz apart, from zero to twelve kilohertz.`,
      show`Labels grow under the ends of the row: 0 Hz and 12 kHz. A note: 20 Hz apart.``40%`((s) => {
        const a0 = label("0 Hz", DIM, 18).moveTo([LEFT, GRID_Y - H / 2 - 0.4]);
        const a1 = label("12 kHz", DIM, 18).moveTo([RIGHT, GRID_Y - H / 2 - 0.4]);
        const step = label("20 Hz apart", DIM, 18).moveTo([0, GRID_Y - H / 2 - 0.4]);
        s.play(m.FadeIn(a0, a1, step));
        bins = m.VGroup(bins, a0, a1, step);
      }),
      say`Each bin gets a magnitude and a phase.`,
      show`Bars rise bin by bin — magnitude as height. A short violet arrow appears on each bar — phase as angle.``100%`((s) => {
        const risen = levels.map((lv, i) => magBar(i, lv));
        const arrows = angles.map((ang, i) => phaseTick(i, ang));
        bars = m.VGroup(...risen);
        phases = m.VGroup(...arrows);
        s.play(m.LaggedStart(...risen.map((b) => m.GrowFromEdge(b, m.DOWN)), { lagRatio: 0.08, runTime: 2.2 }));
        s.play(m.LaggedStart(...arrows.map((a) => m.GrowArrow(a)), { lagRatio: 0.06, runTime: 1.4 }));
      }),

      paragraph`Those bins are the short-time Fourier transform of a one-thousand-two-hundred-sample window — fifty milliseconds of the wave. The inverse transform turns the same bins back into that window of samples.`({
        sources: [NOTES, CODE, MODEL],
      }),
      say`Those bins are the short-time Fourier transform, or STFT, of a one-thousand-two-hundred-sample window.`,
      show`A long sample strip grows under the bins, then compresses upward into the bin row — window to spectrum.``100%`((s) => {
        const strip = m
          .Rectangle({ width: RIGHT - LEFT, height: 0.45 })
          .setStroke(WAVE, { width: 2, opacity: 1 })
          .setFill(WAVE, { opacity: 0.2 })
          .moveTo([0, -1.6]);
        const wName = label("1,200 samples · 50 ms", WAVE, 18).moveTo([0, -2.15]);
        windowBar = m.VGroup(strip, wName);
        s.play(m.FadeIn(strip, wName));
        s.play(strip.animate.moveTo([0, GRID_Y]).stretchToFitHeight(H).setOpacity(0.15), { runTime: 1.5 });
        s.play(m.FadeOut(strip));
      }),
      say`That window is fifty milliseconds of the wave, and the inverse STFT turns the same bins back into its samples.`,
      show`A sample strip grows back out under the bins — spectrum to window. The same window label stays.``75%`((s) => {
        const out = m
          .Rectangle({ width: RIGHT - LEFT, height: 0.45 })
          .setStroke(WAVE, { width: 2, opacity: 1 })
          .setFill(WAVE, { opacity: 0.25 })
          .moveTo([0, GRID_Y]);
        s.play(m.FadeIn(out));
        s.play(out.animate.moveTo([0, -1.6]).stretchToFitHeight(0.45), { runTime: 1.2 });
        windowBar = m.VGroup(windowBar, out);
      }),

      paragraph`Frames advance by a hop of three hundred samples — twelve and a half milliseconds — so each new window overlaps the last by three quarters. A soft window weights the edges; overlap-add blends them.`({
        sources: [NOTES, CODE, MODEL, ARCH],
      }),
      say`Frames advance by a hop of three hundred samples — twelve and a half milliseconds.`,
      show`The bin row and its labels leave. Four overlapping window outlines stack, each shifted by one hop. An amber hop mark is one quarter of a window.``75%`((s) => {
        s.play(m.FadeOut(bins, bars, phases, windowBar));
        const baseY = 0.4;
        const winW = 5.2;
        const hopW = winW / 4;
        const wins = m.VGroup(
          ...[0, 1, 2, 3].map((k) =>
            m
              .Rectangle({ width: winW, height: 0.85 })
              .setStroke(DIM, { width: 2, opacity: 0.55 + 0.1 * k })
              .setFill(FAINT, { opacity: 0.12 })
              .moveTo([-2.2 + k * hopW, baseY - k * 0.15]),
          ),
        );
        const hop = m
          .Rectangle({ width: hopW, height: 0.95 })
          .setStroke(INK, { width: 3, opacity: 1 })
          .setFill(DIM, { opacity: 0.35 })
          .moveTo([-2.2 + 1.5 * hopW, baseY - 0.2]);
        const hopName = label("hop 300 · 12.5 ms", INK, 20).moveTo([0, -1.3]);
        const ov = label("window 1,200 · four hops overlap", DIM, 18).moveTo([0, -1.8]);
        s.play(m.LaggedStart(...wins.submobjects.map((w) => m.FadeIn(w)), { lagRatio: 0.2 }), m.FadeIn(hop, hopName, ov));
        windowBar = m.VGroup(wins, hop, hopName, ov);
      }),
      say`Each new window overlaps the last by three quarters. A soft window weights the edges; overlap-add blends them.`,
      show`The stacked windows dissolve into a green wave that grows from left to right in four grey hops of three hundred samples.``100%`((s) => {
        const w = m.Polyline(...sinePoints(-5.0, 5.0, 0.2, 0.7, 7)).setStroke(WAVE, { width: 3.5, opacity: 1 });
        const marks = m.VGroup(
          ...[0, 1, 2, 3].map((k) => {
            const x = -5.0 + (k + 1) * 2.5;
            return m.Line([x, -0.55], [x, 0.95]).setStroke(DIM, { width: 2, opacity: 0.85 });
          }),
        );
        const tip = label("300 new samples each hop", WAVE, 20).moveTo([0, -1.3]);
        s.play(m.FadeOut(windowBar));
        s.play(m.Create(w, { runTime: 2.2 }), m.FadeIn(marks, tip));
        wave = m.VGroup(w, marks, tip);
      }),

      paragraph`Only three hundred new samples stay for that frame, and the wave grows by that slice each step: eighty frames a second at twenty-four kilohertz.`({
        sources: [NOTES, CODE, MODEL, ARCH],
      }),
      say`Only three hundred new samples stay for that frame, and each step grows the wave by that slice.`,
      say`That makes eighty frames each second, at twenty-four kilohertz.`,
      show`A final note under the wave: 80 frames / s · 24 kHz.``25%`((s) => {
        const tip = label("80 frames / s · 24 kHz", DIM, 18).moveTo([0, -1.9]);
        s.play(m.FadeIn(tip));
        wave = m.VGroup(wave, tip);
      }),
    ];
  },
});
