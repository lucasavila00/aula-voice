import { defineChapter, m, say, show } from "@beff/aula";

import {
  arrow,
  DIM,
  ENERGY,
  FAINT,
  FAULT,
  greyBox,
  INK,
  label,
  paragraph,
  PHASE,
  PITCH,
  WAVE,
} from "./kit.ts";

const NOTES = "02-the-head/notes.md";
const ADR = "../docs/adr/001-run-6-narrator-head.md";
const ARCH = "../docs/arch/run-6-arm-23.md";
const MODEL = "../docs/model.md";

export default defineChapter({
  heading: "The choice",
  metaphor:
    "a fork of research arms that collapses onto one selected path, arm twenty-three, whose flags and release step sit as the chosen head while rejected arms fade.",
  rows: () => {
    let spine: m.Mobject;
    let flags: m.Mobject;
    let release: m.Mobject;
    let rejects: m.Mobject;
    let parity: m.Mobject;

    return [
      paragraph`Run six is arm twenty-three: the conv next source head with seeded source phase, GAN ratio zero point seven, phase loss two point zero, source aperiodic, and harmonic limit zero point two zero eight three; release v0.2.0 is that arm at fifty thousand steps.`({
        sources: [NOTES, ADR, ARCH],
      }),
      say`The research ends on one arm.`,
      show`A vertical amber spine grows in the centre of the frame, labelled arm 23. It is the chosen path.``40%`((s) => {
        const line = m.Line([0, -2.4], [0, 2.4]).setStroke(PITCH, { width: 5, opacity: 1 });
        const name = label("arm 23", PITCH, 28).moveTo([0, 2.75]);
        spine = m.VGroup(line, name);
        s.play(m.Create(line), m.FadeIn(name));
      }),
      say`Its head flags are: head conv next source, source phase seeded, GAN ratio zero point seven, phase loss two point zero, source aperiodic, and harmonic limit zero point two zero eight three.`,
      show`Six small grey flag tiles attach along the spine from top to bottom, each with a short name: convnext-src, seeded, GAN 0.7, phase loss 2.0, aperiodic, limit 0.2083. They fade in one after another.``100%`((s) => {
        const names = ["convnext-src", "seeded", "GAN 0.7", "phase loss 2.0", "aperiodic", "limit 0.2083"];
        const tiles = names.map((n, i) => {
          const y = 1.8 - i * 0.7;
          const side = i % 2 === 0 ? -1 : 1;
          const box = greyBox(side * 2.4, y, 2.8, 0.55, 0.4);
          const t = label(n, INK, 18).moveTo([side * 2.4, y]);
          const link = arrow([side * 0.15, y], [side * (2.4 - 1.4), y], DIM, 2);
          return m.VGroup(link, box, t);
        });
        flags = m.VGroup(...tiles);
        s.play(m.LaggedStart(...tiles.map((t) => m.FadeIn(t, { shift: [0, 0.2] })), { lagRatio: 0.2, runTime: 3 }));
      }),
      say`Release v0.2.0 is that arm at fifty thousand steps.`,
      show`A green badge labelled v0.2.0 · 50k steps grows at the base of the spine.``40%`((s) => {
        const badge = m
          .Rectangle({ width: 3.2, height: 0.7 })
          .setStroke(WAVE, { width: 3, opacity: 1 })
          .setFill(WAVE, { opacity: 0.25 })
          .moveTo([0, -2.7]);
        const t = label("v0.2.0 · 50k steps", WAVE, 22).moveTo([0, -2.7]);
        release = m.VGroup(badge, t);
        s.play(m.FadeIn(release, { scale: 0.6 }));
      }),

      paragraph`Rejected alternatives include a loss or larger head only, the harmonic head with any source phase, no GAN or a stronger GAN on that head, arm twenty-five with more twang, arm twenty-two alone, stable source features, a full source-filter head, Kokoro's decoder, and all-f16 weights.`({
        sources: [NOTES, ADR, MODEL],
      }),
      say`Other arms were tried and dropped.`,
      show`The flag tiles and release badge stay. Five faint grey side branches peel off the spine to the left and right, each ending in a red cross: harmonic head, phase loss only, arm 25, all-f16, source-filter.``100%`((s) => {
        const items: [string, number, number][] = [
          ["harmonic head", -4.2, 1.6],
          ["phase loss only", 4.2, 1.2],
          ["arm 25", -4.2, 0.2],
          ["all-f16", 4.2, -0.3],
          ["source-filter", -4.2, -1.2],
        ];
        const branches = items.map(([name, x, y]) => {
          const link = m
            .DashedLine([0, y], [x > 0 ? 2.2 : -2.2, y], { numDashes: 12 })
            .setStroke(FAINT, { width: 2, opacity: 1 });
          const box = greyBox(x, y, 2.6, 0.5, 0.25);
          box.setStroke(FAINT, { width: 2, opacity: 1 });
          const t = label(name, DIM, 16).moveTo([x, y]);
          const cross = m.Cross(box, { scaleFactor: 0.7 }).setStroke(FAULT, { width: 3, opacity: 1 });
          return m.VGroup(link, box, t, cross);
        });
        rejects = m.VGroup(...branches);
        s.play(m.LaggedStart(...branches.map((b) => m.FadeIn(b)), { lagRatio: 0.2, runTime: 2.5 }));
      }),
      say`Phase loss alone still smeared the first word. The harmonic head fixed lines on some measures, but the owner's ear rejected it.`,
      say`Arm twenty-five had a better spectrum and more twang by the CPP measure. A blind pick of twenty-three against twenty-five was a near tie; the owner kept twenty-three.`,
      say`All-f16 weights moved two of twenty-two texts by one frame. A full source-filter head and Kokoro's own decoder were dropped for quality or size.`,

      paragraph`A consequence of the conv next source head is that parity with PyTorch falls to about fifty to seventy-six decibels, not about one hundred and ten as for the old head, so the engine check must use that lower limit.`({
        sources: [NOTES, ADR, MODEL],
      }),
      say`One consequence sits in the engine check.`,
      show`The rejected branches and the arm twenty-three name fade. Two vertical bars grow beside the spine: a tall amber bar labelled old head, about one hundred and ten dB, and a shorter blue bar labelled new head, about fifty to seventy-six dB. A title parity with PyTorch sits above. Schematic heights only.``100%`((s) => {
        const armName = spine.submobjects[1]!;
        s.play(m.FadeOut(rejects, armName, flags, release));
        const baseY = -2.0;
        const oldH = 3.2;
        const newH = 1.7;
        const oldBar = m
          .Rectangle({ width: 1.1, height: oldH })
          .setStroke(PITCH, { width: 2, opacity: 1 })
          .setFill(PITCH, { opacity: 0.4 })
          .moveTo([-2.4, baseY + oldH / 2]);
        const newBar = m
          .Rectangle({ width: 1.1, height: newH })
          .setStroke(ENERGY, { width: 2, opacity: 1 })
          .setFill(ENERGY, { opacity: 0.45 })
          .moveTo([2.4, baseY + newH / 2]);
        const oldName = label("old head ~110 dB", PITCH, 18).moveTo([-2.4, baseY - 0.4]);
        const newName = label("new head ~50–76 dB", ENERGY, 18).moveTo([2.4, baseY - 0.4]);
        const title = label("parity with PyTorch", INK, 22).moveTo([0, 2.85]);
        parity = m.VGroup(oldBar, newBar, oldName, newName, title);
        s.play(
          m.FadeIn(title),
          m.GrowFromEdge(oldBar, m.DOWN),
          m.GrowFromEdge(newBar, m.DOWN),
          m.FadeIn(oldName, newName),
          { runTime: 2 },
        );
      }),
      say`The engine must accept about fifty decibels for this head, not one hundred and ten.`,
      say`The source input layer alone adds about four hundred and sixty-two thousand parameters. New flags stay off by default, so old checkpoints load unchanged.`,
    ];
  },
});
