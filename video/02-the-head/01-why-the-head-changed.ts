import { defineChapter, m, say, show } from "@beff/aula";

import {
  arrow,
  DIM,
  FAINT,
  FAULT,
  greyBox,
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
    "a plain grey head that paints harmonic lines on a frequency strip: the lines stay clean on the left and break into red dashes on the right, because the phase of each bin drifts from frame to frame.",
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
    let lossShield: m.Mobject;
    let bars: m.Mobject;
    let gate: m.Mobject;

    const part = (x0: number, x1: number): m.Mobject =>
      m
        .Rectangle({ width: x1 - x0, height: HEAD.top - HEAD.bottom })
        .setStroke(DIM, { width: 2, opacity: 1 })
        .setFill(FAINT, { opacity: 0.5 })
        .moveTo([(x0 + x1) / 2, (HEAD.top + HEAD.bottom) / 2]);

    return [
      paragraph`Runs one to five used a plain ConvNeXt head that made magnitude and phase for each of six hundred and one bins, then an inverse STFT; on probe zero the harmonic lines broke above about two point five to three kilohertz.`({
        sources: [NOTES, ADR],
      }),
      say`This video opens the head that video one left as a grey box.`,
      show`A plain grey head box fades in on the left of the frame, with the name head. Nothing else is on screen yet.``25%`((s) => {
        headParts = part(HEAD.left, HEAD.right);
        headLabel = label("head", INK, 26).moveTo([(HEAD.left + HEAD.right) / 2, (HEAD.top + HEAD.bottom) / 2]);
        s.play(m.FadeIn(headParts), m.FadeIn(headLabel));
      }),
      say`Runs one to five used a plain ConvNeXt head of eight blocks.`,
      show`The head box splits into a small input end, a row of eight thin blocks, and a small output end. The name head lifts above the row.``50%`((s) => {
        const x0 = HEAD.left;
        const inEnd = 0.45;
        const outEnd = 0.55;
        const blockLeft = x0 + inEnd + 0.04;
        const blockPitch = (HEAD.right - outEnd - 0.04 - blockLeft) / 8;
        const parts = m.VGroup(
          part(x0, x0 + inEnd),
          ...Array.from({ length: 8 }, (_, i) =>
            part(blockLeft + blockPitch * i + 0.012, blockLeft + blockPitch * (i + 1) - 0.012),
          ),
          part(HEAD.right - outEnd, HEAD.right),
        );
        s.play(m.Transform(headParts, parts), headLabel.animate.moveTo([(HEAD.left + HEAD.right) / 2, HEAD.top + 0.35]));
      }),
      say`For each of six hundred and one bins it made a magnitude and a phase, then an inverse STFT.`,
      show`A grey arrow grows from the output end to the right. A faint frequency strip appears: a vertical axis labelled frequency above the strip, from low at the bottom to high at the top.``50%`((s) => {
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
      say`On probe zero, Kokoro kept clean harmonic lines up to five to seven kilohertz.`,
      show`Eight thin amber harmonic lines draw across the strip, unbroken from left to right. They are schematic: Kokoro's clean case.``75%`((s) => {
        kokoroLines = harmonicLines(SPEC, 8, 1.0, PITCH, PITCH);
        // unbroken: only the solid half; rebuild as full solid lines
        const lines: m.Mobject[] = [];
        for (let i = 0; i < 8; i++) {
          const y = SPEC.bottom + ((i + 0.5) / 8) * (SPEC.top - SPEC.bottom);
          lines.push(m.Line([SPEC.left, y], [SPEC.right, y]).setStroke(PITCH, { width: 2.5, opacity: 0.9 }));
        }
        kokoroLines = m.VGroup(...lines);
        s.play(m.Create(kokoroLines, { runTime: 1.5 }));
      }),
      say`Run one at one hundred thousand steps broke above about two point five kilohertz. Run five broke above about three.`,
      show`The amber lines transform: each stays solid on the left of a break mark near the middle of the strip, then turns into a red dashed segment on the right. A thin red tick marks the break. The Kokoro lines become the student lines.``100%`((s) => {
        studentLines = harmonicLines(SPEC, 8, 0.42, PITCH, FAULT);
        breakMark = m
          .Line([SPEC.left + 0.42 * (SPEC.right - SPEC.left), SPEC.bottom - 0.15], [SPEC.left + 0.42 * (SPEC.right - SPEC.left), SPEC.top + 0.15])
          .setStroke(FAULT, { width: 2, opacity: 0.7 });
        const breakLabel = label("about 2.5–3 kHz", FAULT, 18).moveTo([SPEC.left + 0.42 * (SPEC.right - SPEC.left), SPEC.bottom - 0.45]);
        s.play(m.Transform(kokoroLines, studentLines), m.FadeIn(breakMark), m.FadeIn(breakLabel), { runTime: 3 });
        studentLines = kokoroLines;
        breakMark = m.VGroup(breakMark, breakLabel);
      }),

      paragraph`A harmonic must advance its phase by two pi times frequency times the hop over the sample rate from frame to frame; a ten hertz error is about one eighth of a cycle and the overlap-add smears the line, and no loss sees that phase.`({
        sources: [NOTES, ADR, MODEL],
      }),
      say`A harmonic must move its phase by a fixed step from frame to frame.`,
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
      say`An error of ten hertz is about one eighth of a cycle. The overlap-add then smears the harmonic.`,
      show`A red arc overshoots the next violet dot, and a red smear blot spreads over the right side of the head's output: the phase fault becomes a smear on the line.``25%`((s) => {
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
      say`No loss sees this phase. Mel, STFT magnitudes and the discriminators see magnitudes or short waveforms.`,
      show`A grey shield labelled losses fades in under the phase circle, covering the violet dots from below: magnitudes may pass, phase stays unseen.``15%`((s) => {
        const shield = greyBox(2.2, -1.55, 3.4, 0.9, 0.4);
        const shieldLabel = label("losses see magnitudes", INK, 20).moveTo([2.2, -1.55]);
        lossShield = m.VGroup(shield, shieldLabel);
        s.play(m.FadeIn(lossShield, { shift: [0, 0.3] }));
      }),
      say`Above about two kilohertz, one mel band holds many harmonics.`,

      paragraph`Band periodicity from four to eight kilohertz sat at about zero point two seven three for runs one and five, below random phase at zero point two seven seven, while Kokoro sat at zero point two nine nine; more steps did not help, so the owner gated the release, and harmonic-head attempts failed by the owner's ear.`({
        sources: [NOTES, ADR, MODEL],
      }),
      say`In the four to eight kilohertz band, periodicity of runs one and five sat at about zero point two seven three.`,
      show`The phase circle, smear and loss shield fade out. Three vertical bars grow on the right: a short red bar for the student at zero point two seven three, a slightly taller faint bar for random phase at zero point two seven seven, and a taller amber bar for Kokoro at zero point two nine nine. Small labels name each bar. Schematic heights match those three numbers only.``100%`((s) => {
        s.play(m.FadeOut(phaseDots, smear, lossShield));
        const baseY = -1.8;
        const xs = [1.2, 3.2, 5.2];
        const heights = [0.273 * 8, 0.277 * 8, 0.299 * 8];
        const colors = [FAULT, FAINT, PITCH];
        const names = ["runs 1 & 5", "random", "Kokoro"];
        const group = heights.map((h, i) => {
          const bar = m
            .Rectangle({ width: 0.9, height: h })
            .setStroke(colors[i]!, { width: 2, opacity: 1 })
            .setFill(colors[i]!, { opacity: 0.55 })
            .moveTo([xs[i]!, baseY + h / 2]);
          const name = label(names[i]!, INK, 18).moveTo([xs[i]!, baseY - 0.35]);
          return m.VGroup(bar, name);
        });
        const bandLabel = label("4–8 kHz band periodicity", INK, 22).moveTo([3.2, 1.8]);
        bars = m.VGroup(bandLabel, ...group);
        s.play(
          m.FadeIn(bandLabel),
          m.LaggedStart(...group.map((g) => m.GrowFromEdge(g.submobjects[0]!, m.DOWN)), { lagRatio: 0.3 }),
          m.FadeIn(...group.map((g) => g.submobjects[1]!)),
        );
      }),
      say`That is below random phase at zero point two seven seven. Kokoro sat at zero point two nine nine.`,
      say`More steps did not help. Run five from ten thousand to one hundred thousand did not change that band.`,
      say`The owner made this a gate: no release until the harmonics are fixed in a smoke run.`,
      show`A red gate line drops across the head box, blocking the path from the eight blocks to the right. The periodicity bars fade out to clear the lower half.``40%`((s) => {
        gate = m
          .Line([HEAD.right + 0.02, HEAD.bottom - 0.2], [HEAD.right + 0.02, HEAD.top + 0.2])
          .setStroke(FAULT, { width: 6, opacity: 1 });
        const gateLabel = label("gate", FAULT, 22).moveTo([HEAD.right + 0.55, HEAD.top + 0.35]);
        s.play(m.Create(gate), m.FadeIn(gateLabel), m.FadeOut(bars));
        gate = m.VGroup(gate, gateLabel);
      }),
      say`Harmonic-head attempts with a pulse source fixed the lines on some measures, but the owner's ear rejected them. Phase loss alone on the plain head still smeared the first word.`,
      show`Two faint rejected forks peel off below the head: one labelled harmonic head, one labelled phase loss only. Both end in a red cross mark. The gate stays on the plain head.``10%`((s) => {
        const forkLabel1 = label("harmonic head", DIM, 18).moveTo([1.4, -2.55]);
        const forkLabel2 = label("phase loss only", DIM, 18).moveTo([5.0, -2.55]);
        const fork1 = m.VGroup(
          arrow([HEAD.left + 1.2, HEAD.bottom], [0.5, -2.4], DIM, 2),
          forkLabel1,
          m.Cross(forkLabel1, { scaleFactor: 1.4 }).setStroke(FAULT, { width: 3 }),
        );
        const fork2 = m.VGroup(
          arrow([HEAD.left + 2.4, HEAD.bottom], [4.0, -2.4], DIM, 2),
          forkLabel2,
          m.Cross(forkLabel2, { scaleFactor: 1.4 }).setStroke(FAULT, { width: 3 }),
        );
        s.play(m.FadeIn(fork1, fork2, { lagRatio: 0.2 }));
      }),
    ];
  },
});
