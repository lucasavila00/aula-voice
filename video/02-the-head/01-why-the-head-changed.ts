import { defineChapter, m, say, show } from "@beff/aula";

import {
  arrow,
  DIM,
  FAINT,
  FAULT,
  harmonicLines,
  INK,
  label,
  paragraph,
  PHASE,
  PITCH,
  type Box,
} from "./kit.ts";

const NOTES = "02-the-head/notes.md";
const ADR = "../docs/adr/001-run-6-narrator-head.md";
const MODEL = "../docs/model.md";

const HEAD: Box = { left: -5.2, right: -0.4, bottom: -0.9, top: 1.3 };
const SPEC: Box = { left: 0.8, right: 6.2, bottom: -1.4, top: 2.0 };

export default defineChapter({
  heading: "Why the head changed",
  metaphor:
    "a plain grey head that paints harmonic lines on a frequency strip: the lines stay clean on the left and break into red dashes on the right, because each frequency had to invent its own phase.",
  rows: () => {
    let headParts: m.Mobject;
    let headLabel: m.Mobject;
    let outArrow: m.Mobject;
    let axis: m.Mobject;
    let kokoroLines: m.Mobject;
    let studentLines: m.Mobject;
    let breakMark: m.Mobject;
    let phaseDots: m.Mobject;
    let smear: m.Mobject;
    let gate: m.Mobject;

    const part = (x0: number, x1: number): m.Mobject =>
      m
        .Rectangle({ width: x1 - x0, height: HEAD.top - HEAD.bottom })
        .setStroke(DIM, { width: 2, opacity: 1 })
        .setFill(FAINT, { opacity: 0.5 })
        .moveTo([(x0 + x1) / 2, (HEAD.top + HEAD.bottom) / 2]);

    return [
      paragraph`Runs one to five used a plain head that invented magnitude and phase for every frequency on its own. High harmonics smeared. That blocked the release.`({
        sources: [NOTES, ADR],
      }),
      say`This video opens the head that video one left as a grey box.`,
      show`A plain grey head box fades in on the left of the frame, with the name head. Nothing else is on screen yet.``25%`((s) => {
        headParts = part(HEAD.left, HEAD.right);
        headLabel = label("head", INK, 26).moveTo([(HEAD.left + HEAD.right) / 2, (HEAD.top + HEAD.bottom) / 2]);
        s.play(m.FadeIn(headParts), m.FadeIn(headLabel));
      }),
      say`Runs one to five used a plain head. For every frequency it painted a magnitude and a phase, then turned that into a wave.`,
      show`A grey arrow grows from the head to the right. A faint frequency strip appears: a vertical axis labelled frequency, from low at the bottom to high at the top.``50%`((s) => {
        outArrow = arrow([HEAD.right + 0.05, 0.2], [SPEC.left - 0.15, 0.2]);
        const axisLine = m.Line([SPEC.left, SPEC.bottom], [SPEC.left, SPEC.top]).setStroke(DIM, { width: 3, opacity: 1 });
        const ticks = m.VGroup(
          ...[0, 0.35, 0.7, 1].map((t) => {
            const y = SPEC.bottom + t * (SPEC.top - SPEC.bottom);
            return m.Line([SPEC.left - 0.1, y], [SPEC.left + 0.08, y]).setStroke(DIM, { width: 2, opacity: 1 });
          }),
        );
        const freqName = label("frequency", DIM, 20).moveTo([(SPEC.left + SPEC.right) / 2, SPEC.top + 0.35]);
        axis = m.VGroup(axisLine, ticks, freqName);
        s.play(m.GrowArrow(outArrow), m.FadeIn(axis));
      }),
      say`A clean voice keeps harmonic lines sharp up the strip.`,
      show`Eight thin amber harmonic lines draw across the strip, unbroken from left to right. They are schematic: the clean case.``75%`((s) => {
        const lines: m.Mobject[] = [];
        for (let i = 0; i < 8; i++) {
          const y = SPEC.bottom + ((i + 0.5) / 8) * (SPEC.top - SPEC.bottom);
          lines.push(m.Line([SPEC.left, y], [SPEC.right, y]).setStroke(PITCH, { width: 2.5, opacity: 0.9 }));
        }
        kokoroLines = m.VGroup(...lines);
        s.play(m.Create(kokoroLines, { runTime: 1.5 }));
      }),
      say`With the plain head, those lines broke in the high part of the strip. More training steps did not fix it.`,
      show`The amber lines transform: each stays solid on the left of a break mark near the middle of the strip, then turns into a red dashed segment on the right. A thin red tick marks the break.``100%`((s) => {
        studentLines = harmonicLines(SPEC, 8, 0.42, PITCH, FAULT);
        breakMark = m
          .Line([SPEC.left + 0.42 * (SPEC.right - SPEC.left), SPEC.bottom - 0.15], [SPEC.left + 0.42 * (SPEC.right - SPEC.left), SPEC.top + 0.15])
          .setStroke(FAULT, { width: 2, opacity: 0.7 });
        const breakLabel = label("high harmonics break", FAULT, 18).moveTo([
          SPEC.left + 0.42 * (SPEC.right - SPEC.left),
          SPEC.bottom - 0.45,
        ]);
        s.play(m.Transform(kokoroLines, studentLines), m.FadeIn(breakMark), m.FadeIn(breakLabel), { runTime: 3 });
        studentLines = kokoroLines;
        breakMark = m.VGroup(breakMark, breakLabel);
      }),

      paragraph`Each harmonic must advance its phase by a fixed step from frame to frame. A small pitch error becomes a smear on the line. The training losses never see that phase — they look at magnitudes and short waveforms.`({
        sources: [NOTES, ADR, MODEL],
      }),
      say`Each harmonic must advance its phase by a fixed step from frame to frame.`,
      show`The frequency strip and broken lines fade out. Three violet phase dots appear in a row to the right of the head, each a step further around a faint circle: the correct advance of one harmonic.``50%`((s) => {
        s.play(m.FadeOut(outArrow, axis, studentLines, breakMark));
        const cx = 2.2;
        const cy = 0.3;
        const ring = m.Circle({ radius: 0.85 }).setStroke(FAINT, { width: 2, opacity: 1 }).moveTo([cx, cy]);
        const dots = [0, 0.35, 0.7].map((t) => {
          const ang = -Math.PI / 2 + t * Math.PI;
          return m.Dot([cx + 0.85 * Math.cos(ang), cy + 0.85 * Math.sin(ang)], {
            radius: 0.08,
            color: PHASE,
          });
        });
        const stepArrow = arrow(
          [cx + 0.85 * Math.cos(-Math.PI / 2), cy + 0.85 * Math.sin(-Math.PI / 2) + 0.05],
          [cx + 0.85 * Math.cos(-Math.PI / 2 + 0.35 * Math.PI) - 0.05, cy + 0.85 * Math.sin(-Math.PI / 2 + 0.35 * Math.PI)],
          PHASE,
          2,
        );
        phaseDots = m.VGroup(ring, ...dots, stepArrow);
        s.play(m.FadeIn(phaseDots));
      }),
      say`A small pitch error becomes a smear on the line.`,
      show`A red arc overshoots the next violet dot, and a red smear blot spreads over the right side of the head's output.``40%`((s) => {
        const smearBlob = m
          .Ellipse({ width: 1.6, height: 0.7 })
          .setStroke(FAULT, { width: 0 })
          .setFill(FAULT, { opacity: 0.45 })
          .moveTo([HEAD.right + 1.1, 0.2]);
        const overshoot = m
          .Arc({
            radius: 0.85,
            startAngle: -Math.PI / 2 + 0.35 * Math.PI,
            angle: 0.45,
            arcCenter: [2.2, 0.3],
          })
          .setStroke(FAULT, { width: 4, opacity: 1 });
        smear = m.VGroup(smearBlob, overshoot);
        s.play(m.Create(overshoot), m.FadeIn(smearBlob));
      }),
      say`The losses never see that phase. They look at magnitudes and short waveforms.`,

      paragraph`The owner made this a gate: no release until the harmonics were fixed. Early attempts that only added a phase loss, or swapped in a pulse harmonic head, still failed the ear.`({
        sources: [NOTES, ADR],
      }),
      say`The owner made this a gate: no release until the harmonics were fixed.`,
      show`A red gate line drops across the head box, blocking the path out to the right. The phase circle and smear fade out. The gate stays.``50%`((s) => {
        gate = m
          .Line([HEAD.right + 0.02, HEAD.bottom - 0.2], [HEAD.right + 0.02, HEAD.top + 0.2])
          .setStroke(FAULT, { width: 6, opacity: 1 });
        const gateLabel = label("gate", FAULT, 22).moveTo([HEAD.right + 0.55, HEAD.top + 0.35]);
        s.play(m.Create(gate), m.FadeIn(gateLabel), m.FadeOut(phaseDots, smear));
        gate = m.VGroup(gate, gateLabel);
      }),
      say`A phase loss alone still smeared the first word. A pulse harmonic head fixed lines on some measures, but the ear rejected it.`,
      say`The next chapters show the head that passed that gate.`,
    ];
  },
});
