import { defineChapter, m, say, show } from "@beff/aula";

import { DIM, ENERGY, greyBox, INK, label, paragraph, PITCH, WAVE } from "./kit.ts";

const NOTES = "02-the-head/notes.md";
const ADR = "../docs/adr/001-run-6-narrator-head.md";
const ARCH = "../docs/arch/run-6-arm-23.md";

export default defineChapter({
  heading: "The choice",
  metaphor: "one path kept after listening: arm twenty-three becomes the release head.",
  rows: () => {
    let spine: m.Mobject;
    let badge: m.Mobject;
    let note: m.Mobject;

    return [
      paragraph`Several heads were tried. The release keeps one: arm twenty-three at fifty thousand steps (v0.2.0). The owner's ear was the judge; the numbers supported the pick but did not replace it. Flag inventories and rejected arms live in the ADR.`({
        sources: [NOTES, ADR, ARCH],
      }),
      say`Several heads were tried. The release keeps one.`,
      show`A vertical amber spine grows in the centre, labelled arm 23.``40%`((s) => {
        const line = m.Line([0, -1.6], [0, 2.0]).setStroke(PITCH, { width: 5, opacity: 1 });
        const name = label("arm 23", PITCH, 28).moveTo([0, 2.4]);
        spine = m.VGroup(line, name);
        s.play(m.Create(line), m.FadeIn(name));
      }),
      say`Arm twenty-three at fifty thousand steps is release v0.2.0.`,
      show`A green badge labelled v0.2.0 · 50k steps grows at the base of the spine.``40%`((s) => {
        const rect = m
          .Rectangle({ width: 3.2, height: 0.7 })
          .setStroke(WAVE, { width: 3, opacity: 1 })
          .setFill(WAVE, { opacity: 0.25 })
          .moveTo([0, -2.1]);
        const t = label("v0.2.0 · 50k steps", WAVE, 22).moveTo([0, -2.1]);
        badge = m.VGroup(rect, t);
        s.play(m.FadeIn(badge, { scale: 0.6 }));
      }),
      say`The owner's ear picked it. The measures supported the pick; they did not replace the ear.`,
      show`Two short chips fade in beside the spine: ear is judge, and numbers support.``50%`((s) => {
        const a = greyBox(-3.6, 0.6, 2.6, 0.65, 0.35);
        const at = label("ear is judge", INK, 18).moveTo([-3.6, 0.6]);
        const b = greyBox(3.6, 0.6, 2.8, 0.65, 0.35);
        const bt = label("numbers support", INK, 18).moveTo([3.6, 0.6]);
        note = m.VGroup(a, at, b, bt);
        s.play(m.FadeIn(note));
      }),
      say`Export parity with PyTorch is a bit looser than with the old head. The details are in the docs.`,
      show`Under the chips, a short dim note fades in: parity details → docs.``25%`((s) => {
        const tip = label("parity details → docs", DIM, 20).moveTo([0, -0.6]);
        s.play(m.FadeIn(tip));
        note = m.VGroup(note, tip);
      }),
      say`That is the head that ships.`,
      show`The chips and tip leave. The spine and the release badge stay.``25%`((s) => {
        s.play(m.FadeOut(note));
        const stay = label("this head ships", ENERGY, 24).moveTo([0, 0.4]);
        s.play(m.FadeIn(stay));
        note = stay;
      }),
    ];
  },
});
