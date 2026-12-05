import { defineChapter, m, say, show } from "@beff/aula";

import {
  arrow,
  FAINT,
  FAULT,
  greyBox,
  harmonicLines,
  INK,
  label,
  paragraph,
  PHASE,
  PITCH,
  WAVE,
  sinePoints,
  type Box,
} from "./kit.ts";

const NOTES = "02-the-head/notes.md";
const ADR = "../docs/adr/001-run-6-narrator-head.md";
const ARCH = "../docs/arch/run-6-arm-23.md";

export default defineChapter({
  heading: "In short",
  metaphor:
    "the three core objects of this video side by side: the broken plain head, the seeded source into the trunk, and the chosen arm twenty-three path to the wave.",
  rows: () => {
    let plain: m.Mobject;
    let source: m.Mobject;
    let chosen: m.Mobject;

    const SPEC: Box = { left: -5.8, right: -2.6, bottom: -0.4, top: 1.6 };

    return [
      paragraph`The old head invented phase per frequency, so the high harmonics smeared and blocked the release.`({
        sources: [NOTES, ADR],
      }),
      say`Here is this video in short.`,
      show`On the left, a small grey head of eight blocks appears with a frequency strip beside it: amber lines solid below a red break, dashed above. The name plain head sits under it.``75%`((s) => {
        const head = greyBox(-5.9, 0.6, 1.3, 1.6, 0.4);
        const headName = label("plain", INK, 18).moveTo([-5.9, 0.6]);
        const lines = harmonicLines(SPEC, 5, 0.4, PITCH, FAULT);
        const title = label("plain head", INK, 20).moveTo([-4.2, -1.0]);
        plain = m.VGroup(head, headName, lines, title);
        s.play(m.FadeIn(head, headName), m.Create(lines), m.FadeIn(title));
      }),
      say`The old head broke the high harmonics. That blocked the release.`,

      paragraph`The new head starts from a harmonic source at the predicted pitch, cut at five kilohertz; the trunk corrects phase and adds an aperiodic part, then an inverse STFT lays the wave.`({
        sources: [NOTES, ARCH],
      }),
      say`The new head starts from a source at the predicted pitch.`,
      show`In the centre, three amber sine stubs stack, with a cut mark at five kilohertz, feeding a small grey trunk box. A violet aperiodic hatch sits under the trunk.``25%`((s) => {
        const waves = m.VGroup(
          ...[1, 2, 3].map((c, i) =>
            m.Polyline(...sinePoints(-1.6, 0.4, 1.0 - i * 0.35, 0.2, c)).setStroke(PITCH, {
              width: 2,
              opacity: 0.9 - i * 0.15,
            }),
          ),
        );
        const cut = m.Line([0.4, -0.2], [0.4, 1.4]).setStroke(PITCH, { width: 2, opacity: 1 });
        const trunk = greyBox(1.5, 0.6, 1.4, 1.5, 0.4);
        const trunkName = label("trunk", INK, 18).moveTo([1.5, 0.6]);
        const into = arrow([0.5, 0.6], [0.8, 0.6], PITCH, 2);
        const hatch = m.VGroup(
          ...Array.from({ length: 4 }, (_, i) =>
            m
              .DashedLine([1.0 + i * 0.25, -0.05], [1.15 + i * 0.25, 0.35], { numDashes: 3 })
              .setStroke(PHASE, { width: 1.5, opacity: 0.6 }),
          ),
        );
        const title = label("source → trunk", INK, 20).moveTo([0.2, -1.0]);
        source = m.VGroup(waves, cut, into, trunk, trunkName, hatch, title);
        s.play(m.Create(waves), m.FadeIn(cut, into, trunk, trunkName, hatch, title));
      }),
      say`Above five kilohertz, and in the aperiodic part, the head makes its own sound.`,

      paragraph`Arm twenty-three at fifty thousand steps is the release; the owner's ear chose it.`({
        sources: [NOTES, ADR],
      }),
      say`Arm twenty-three at fifty thousand steps is the release.`,
      show`On the right, a short amber spine labelled arm 23 grows, with a green v0.2.0 badge under it, and a green wave drawing out to the right.``25%`((s) => {
        const spine = m.Line([3.6, -0.3], [3.6, 1.5]).setStroke(PITCH, { width: 4, opacity: 1 });
        const name = label("arm 23", PITCH, 20).moveTo([3.6, 1.8]);
        const badge = m
          .Rectangle({ width: 1.8, height: 0.45 })
          .setStroke(WAVE, { width: 2, opacity: 1 })
          .setFill(WAVE, { opacity: 0.3 })
          .moveTo([3.6, -0.7]);
        const badgeText = label("v0.2.0", WAVE, 18).moveTo([3.6, -0.7]);
        const w = m.Polyline(...sinePoints(4.3, 6.4, 0.5, 0.35, 4)).setStroke(WAVE, { width: 3, opacity: 1 });
        const title = label("the choice", INK, 20).moveTo([4.5, -1.0]);
        chosen = m.VGroup(spine, name, badge, badgeText, w, title);
        s.play(m.Create(spine), m.FadeIn(name, badge, badgeText), m.Create(w), m.FadeIn(title));
      }),
      say`The owner's ear chose it.`,

      paragraph`The recap ends on the plain head, the source into the trunk, and the chosen arm, side by side.`({
        sources: ["recap"],
      }),
      say`That is the head: why the plain one failed, how the source and trunk work, and which arm shipped.`,
      show`The three groups stay side by side at a readable size: plain head on the left, source into trunk in the centre, arm twenty-three and the wave on the right. No new object appears. A faint underline passes under all three.``40%`((s) => {
        const underline = m.Line([-6.2, -1.4], [6.4, -1.4]).setStroke(FAINT, { width: 2, opacity: 1 });
        s.play(
          m.Create(underline),
          plain.animate.setOpacity(1),
          source.animate.setOpacity(1),
          chosen.animate.setOpacity(1),
        );
      }),
    ];
  },
});
