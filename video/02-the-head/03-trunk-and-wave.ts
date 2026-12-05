import { defineChapter, m, say, show } from "@beff/aula";

import {
  arrow,
  DIM,
  ENERGY,
  FAINT,
  greyBox,
  INK,
  label,
  paragraph,
  PHASE,
  PITCH,
  VOICE,
  WAVE,
  sinePoints,
} from "./kit.ts";

const NOTES = "02-the-head/notes.md";
const ARCH = "../docs/arch/run-6-arm-23.md";
const ADR = "../docs/adr/001-run-6-narrator-head.md";
const MODEL = "../docs/model.md";

export default defineChapter({
  heading: "Trunk and wave",
  metaphor:
    "pitch, voicing and energy meet a source at F0 in a ConvNeXt trunk; the trunk paints a spectrum with an aperiodic hatch, and an inverse STFT lays the green wave.",
  rows: () => {
    let bodyIn: m.Mobject;
    let sourceIn: m.Mobject;
    let trunk: m.Mobject;
    let spectrum: m.Mobject;
    let wave: m.Mobject;

    return [
      paragraph`The trunk is a ConvNeXt stack. It takes pitch, voicing, energy and the source, learns a smooth phase correction on top of that source, adds an aperiodic part, and an inverse STFT lays the wave.`({
        sources: [NOTES, ARCH, ADR, MODEL],
      }),
      say`The trunk has two doors.`,
      show`A grey box labelled body fades in on the upper left. Three thin coloured arrows (amber pitch, teal voicing, blue energy) point into it from further left.``50%`((s) => {
        const box = greyBox(-3.8, 1.3, 2.2, 1.1, 0.4);
        const name = label("body", INK, 20).moveTo([-3.8, 1.3]);
        const feeds = m.VGroup(
          arrow([-5.6, 1.85], [-4.9, 1.55], PITCH, 2),
          arrow([-5.6, 1.3], [-4.9, 1.3], VOICE, 2),
          arrow([-5.6, 0.75], [-4.9, 1.05], ENERGY, 2),
        );
        const names = m.VGroup(
          label("pitch", PITCH, 16).moveTo([-6.1, 1.85]),
          label("voicing", VOICE, 16).moveTo([-6.15, 1.3]),
          label("energy", ENERGY, 16).moveTo([-6.15, 0.75]),
        );
        bodyIn = m.VGroup(box, name, feeds, names);
        s.play(m.FadeIn(box, name), m.Create(feeds), m.FadeIn(names));
      }),
      say`One door takes pitch, voicing and energy. The other takes the source from the last chapter.`,
      show`A second grey box labelled source fades in under the first. Three short violet and blue rails from the left enter it.``40%`((s) => {
        const box = greyBox(-3.8, -0.6, 2.2, 1.1, 0.4);
        const name = label("source", INK, 20).moveTo([-3.8, -0.6]);
        const rails = m.VGroup(
          ...[0.85, 0.1, -0.65].map((y, i) => {
            const color = i === 0 ? ENERGY : PHASE;
            return m
              .Rectangle({ width: 1.2, height: 0.22 })
              .setStroke(color, { width: 1.5, opacity: 1 })
              .setFill(color, { opacity: 0.4 })
              .moveTo([-5.6, y - 0.7]);
          }),
        );
        const into = arrow([-4.95, -0.6], [-4.9, -0.6], PHASE, 2);
        sourceIn = m.VGroup(box, name, rails, into);
        s.play(m.FadeIn(box, name), m.FadeIn(rails), m.GrowArrow(into));
      }),
      say`Both feed a ConvNeXt trunk in the middle — the same kind of stack as the old plain head, but now it starts from the source instead of inventing phase.`,
      show`A wide grey trunk box grows at the centre, labelled ConvNeXt trunk. Two arrows run into it from body above and source below.``40%`((s) => {
        const box = greyBox(1.0, 0.35, 3.6, 2.4, 0.4);
        const name = label("ConvNeXt trunk", INK, 22).moveTo([1.0, 0.35]);
        const a1 = arrow([-2.7, 1.3], [-0.85, 0.9], DIM, 2);
        const a2 = arrow([-2.7, -0.6], [-0.85, -0.2], DIM, 2);
        trunk = m.VGroup(box, name, a1, a2);
        s.play(m.FadeIn(box, name), m.GrowArrow(a1), m.GrowArrow(a2));
      }),

      paragraph`For each frequency the trunk makes a magnitude and a small phase correction. The output phase is that correction times the source phasor, so each harmonic still follows F0. An aperiodic part fills the sound between the harmonics; above about five kilohertz the head also makes its own sound.`({
        sources: [NOTES, ARCH, ADR, MODEL],
      }),
      say`For each frequency the trunk makes a magnitude and a small phase correction.`,
      show`Below the trunk, a schematic spectrum appears: a blue magnitude envelope over a row of violet phase ticks. An amber source phasor arrow sits on the right.``75%`((s) => {
        const base = m.Line([-1.5, -2.0], [3.5, -2.0]).setStroke(FAINT, { width: 2, opacity: 1 });
        const magPoints: m.Point[] = [];
        for (let i = 0; i <= 24; i++) {
          const t = i / 24;
          const x = -1.5 + t * 5.0;
          const y = -2.0 + 0.25 + 1.1 * Math.exp(-3 * t) * (0.6 + 0.4 * Math.sin(8 * t));
          magPoints.push([x, y]);
        }
        const mag = m.Polyline(...magPoints).setStroke(ENERGY, { width: 3, opacity: 1 });
        const ticks = m.VGroup(
          ...Array.from({ length: 12 }, (_, i) => {
            const x = -1.3 + i * 0.35;
            return m.Line([x, -1.95], [x, -1.75]).setStroke(PHASE, { width: 2, opacity: 1 });
          }),
        );
        const cx: m.Point = [5.0, -1.2];
        const phasor = arrow(cx, [cx[0]! + 0.55, cx[1]! + 0.35], PITCH, 3);
        const ring = m.Circle({ radius: 0.4 }).setStroke(PITCH, { width: 2, opacity: 0.7 }).moveTo(cx);
        const name = label("follows pitch", PITCH, 16).moveTo([5.0, -0.5]);
        spectrum = m.VGroup(base, mag, ticks, phasor, ring, name);
        s.play(m.Create(base), m.Create(mag), m.FadeIn(ticks), m.FadeIn(ring, name), m.GrowArrow(phasor));
      }),
      say`The output phase is that correction times the source, so each harmonic still follows the pitch.`,
      say`An aperiodic part fills the sound between the harmonics. Above about five kilohertz, the head makes its own sound too.`,
      show`A faint violet hatch pattern fades in under the magnitude envelope, labelled aperiodic. A dim note marks the high band: own sound.``50%`((s) => {
        const hatch = m.VGroup(
          ...Array.from({ length: 10 }, (_, i) =>
            m
              .DashedLine([-1.4 + i * 0.45, -1.95], [-1.2 + i * 0.45, -1.35], { numDashes: 4 })
              .setStroke(PHASE, { width: 1.5, opacity: 0.55 }),
          ),
        );
        const name = label("aperiodic", PHASE, 16).moveTo([2.8, -2.45]);
        const own = label("above ~5 kHz: own sound", DIM, 16).moveTo([1.0, -0.55]);
        s.play(m.FadeIn(hatch), m.FadeIn(name, own));
        spectrum = m.VGroup(spectrum, hatch, name, own);
      }),
      say`An inverse STFT turns that spectrum into the wave.`,
      show`The spectrum and the trunk compress and become a green wave outline that draws left to right across the lower half of the frame. The left-side body and source stay faintly.``100%`((s) => {
        const w = m.Polyline(...sinePoints(-2.5, 6.2, -2.2, 0.55, 6)).setStroke(WAVE, { width: 3.5, opacity: 1 });
        const wName = label("wave", WAVE, 22).moveTo([1.8, -2.95]);
        wave = m.VGroup(w, wName);
        s.play(m.FadeOut(spectrum, trunk, { targetPosition: [5.5, -2.2], scale: 0.15 }), m.Create(w, { runTime: 2 }), m.FadeIn(wName));
      }),
      say`There is no noise and no sampling. The same tokens give the same wave.`,
      show`A second, identical green wave draws under the first: same tokens, same wave. The left-side body and source doors stay.``75%`((s) => {
        const w2 = m
          .Polyline(...sinePoints(-2.5, 6.2, -2.2, 0.55, 6))
          .setStroke(WAVE, { width: 2.5, opacity: 0.45 })
          .shift([0, -0.85]);
        s.play(m.Create(w2, { runTime: 1.5 }), bodyIn.animate.setOpacity(0.55), sourceIn.animate.setOpacity(0.55));
        wave = m.VGroup(wave, w2);
      }),
    ];
  },
});
