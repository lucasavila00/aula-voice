import { defineChapter, m, say, show } from "@beff/aula";

import { DIM, ENERGY, FAINT, FAULT, greyBox, INK, label, paragraph, PITCH, WAVE } from "./kit.ts";

const NOTES = "02-the-head/notes.md";
const ADR = "../docs/adr/001-run-6-narrator-head.md";
const ARCH = "../docs/arch/run-6-arm-23.md";

export default defineChapter({
  heading: "The choice",
  metaphor: "a fork of tried heads that collapses onto one selected path: arm twenty-three becomes the release.",
  rows: () => {
    let spine: m.Mobject;
    let badge: m.Mobject;
    let rejects: m.Mobject;
    let note: m.Mobject;

    return [
      paragraph`Several heads were tried. The release keeps one: arm twenty-three at fifty thousand steps (v0.2.0) — the ConvNeXt source head with a seeded source at F0. Flag inventories live in the ADR.`({
        sources: [NOTES, ADR, ARCH],
      }),
      say`Several heads were tried. The release keeps one.`,
      show`A vertical amber spine grows in the centre, labelled arm 23.``40%`((s) => {
        const line = m.Line([0, -1.8], [0, 2.2]).setStroke(PITCH, { width: 5, opacity: 1 });
        const name = label("arm 23", PITCH, 28).moveTo([0, 2.55]);
        spine = m.VGroup(line, name);
        s.play(m.Create(line), m.FadeIn(name));
      }),
      say`Arm twenty-three is the ConvNeXt source head: a seeded source at the predicted pitch, cut at about five kilohertz, with an aperiodic part.`,
      show`Three short chips fade in along the spine: source at F0, cut ~5 kHz, aperiodic.``75%`((s) => {
        const names = ["source at F0", "cut ~5 kHz", "aperiodic"];
        const chips = names.map((n, i) => {
          const y = 1.2 - i * 0.85;
          const side = i % 2 === 0 ? -1 : 1;
          const box = greyBox(side * 2.6, y, 2.9, 0.6, 0.4);
          const t = label(n, INK, 18).moveTo([side * 2.6, y]);
          return m.VGroup(box, t);
        });
        note = m.VGroup(...chips);
        s.play(m.LaggedStart(...chips.map((c) => m.FadeIn(c, { shift: [0, 0.15] })), { lagRatio: 0.2, runTime: 2 }));
      }),
      say`Release v0.2.0 is that arm at fifty thousand steps.`,
      show`A green badge labelled v0.2.0 · 50k steps grows at the base of the spine.``40%`((s) => {
        const rect = m
          .Rectangle({ width: 3.2, height: 0.7 })
          .setStroke(WAVE, { width: 3, opacity: 1 })
          .setFill(WAVE, { opacity: 0.25 })
          .moveTo([0, -2.3]);
        const t = label("v0.2.0 · 50k steps", WAVE, 22).moveTo([0, -2.3]);
        badge = m.VGroup(rect, t);
        s.play(m.FadeIn(badge, { scale: 0.6 }));
      }),

      paragraph`Other paths were tried and dropped: a phase loss alone still smeared the first word; a pulse harmonic head fixed lines on some measures but failed the ear; arm twenty-five had a better spectrum and more twang — a blind pick against twenty-three was a near tie, and the owner kept twenty-three.`({
        sources: [NOTES, ADR],
      }),
      say`Other paths were tried and dropped.`,
      show`The three chips leave. Three faint side branches peel off the spine, each ending in a red cross: phase loss alone, pulse harmonic head, arm 25.``100%`((s) => {
        s.play(m.FadeOut(note));
        const items: [string, number, number][] = [
          ["phase loss alone", -3.8, 1.3],
          ["pulse harmonic head", 3.8, 0.4],
          ["arm 25 · more twang", -3.8, -0.6],
        ];
        const branches = items.map(([name, x, y]) => {
          const link = m
            .DashedLine([0, y], [x > 0 ? 2.0 : -2.0, y], { numDashes: 10 })
            .setStroke(FAINT, { width: 2, opacity: 1 });
          const box = greyBox(x, y, 2.8, 0.55, 0.25);
          box.setStroke(FAINT, { width: 2, opacity: 1 });
          const t = label(name, DIM, 16).moveTo([x, y]);
          const cross = m.Cross(box, { scaleFactor: 0.7 }).setStroke(FAULT, { width: 3, opacity: 1 });
          return m.VGroup(link, box, t, cross);
        });
        rejects = m.VGroup(...branches);
        s.play(m.LaggedStart(...branches.map((b) => m.FadeIn(b)), { lagRatio: 0.2, runTime: 2.2 }));
      }),
      say`A phase loss alone still smeared the first word. A pulse harmonic head failed the ear.`,
      say`Arm twenty-five had a better spectrum and more twang. A blind pick against twenty-three was a near tie. The owner kept twenty-three.`,

      paragraph`The owner's ear is the judge. The numbers support the pick; they do not replace it. Export parity with PyTorch is a bit looser than with the old head — details in the docs.`({
        sources: [NOTES, ADR],
      }),
      say`The owner's ear is the judge. The numbers support the pick; they do not replace it.`,
      show`The rejected branches leave. Two chips fade in beside the spine: ear is judge, and numbers support.``50%`((s) => {
        s.play(m.FadeOut(rejects));
        const a = greyBox(-3.6, 0.5, 2.6, 0.65, 0.35);
        const at = label("ear is judge", INK, 18).moveTo([-3.6, 0.5]);
        const b = greyBox(3.6, 0.5, 2.8, 0.65, 0.35);
        const bt = label("numbers support", INK, 18).moveTo([3.6, 0.5]);
        note = m.VGroup(a, at, b, bt);
        s.play(m.FadeIn(note));
      }),
      say`Export parity with PyTorch is a bit looser than with the old head. The details are in the docs.`,
      show`Under the chips, a short dim note fades in: parity details → docs.``25%`((s) => {
        const tip = label("parity details → docs", DIM, 20).moveTo([0, -0.7]);
        s.play(m.FadeIn(tip));
        note = m.VGroup(note, tip);
      }),
      say`That is the head that ships.`,
      show`The chips and tip leave. The spine and the release badge stay. A short amber line: this head ships.``25%`((s) => {
        s.play(m.FadeOut(note));
        const stay = label("this head ships", ENERGY, 24).moveTo([0, 0.3]);
        s.play(m.FadeIn(stay));
      }),
    ];
  },
});
