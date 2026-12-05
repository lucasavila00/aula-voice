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
const CODE = "../src/aula_voice/model.py";

export default defineChapter({
  heading: "Trunk and wave",
  metaphor:
    "two inputs meet in a trunk of eight ConvNeXt blocks: body and prosody on one side, source features on the other; the trunk paints a spectrum from the source phasor plus an aperiodic table, and an inverse STFT lays the green wave.",
  rows: () => {
    let embed: m.Mobject;
    let sourceIn: m.Mobject;
    let trunk: m.Mobject;
    let out: m.Mobject;
    let spectrum: m.Mobject;
    let wave: m.Mobject;
    let sizeLabel: m.Mobject;

    const block = (x: number, y: number, w: number, h: number, name: string, color: m.Color = DIM): m.Mobject => {
      const box = greyBox(x, y, w, h, 0.4);
      box.setStroke(color, { width: 2, opacity: 1 });
      const t = label(name, INK, 18).moveTo([x, y]);
      return m.VGroup(box, t);
    };

    return [
      paragraph`The trunk takes body B with pitch, voicing and energy through head.embed from one hundred and ninety-five to two hundred and fifty-six channels, adds the source features through head.source_in from one thousand eight hundred and three to two hundred and fifty-six, then runs eight ConvNeXt blocks and head.out back to one thousand eight hundred and three.`({
        sources: [NOTES, ARCH, CODE],
      }),
      say`The trunk has two doors.`,
      show`A grey box labelled head.embed fades in on the upper left. Three thin coloured arrows (amber pitch, teal voicing, blue energy) and one dashed grey arrow (state of B) point into it from further left.``50%`((s) => {
        embed = block(-3.8, 1.3, 2.2, 1.1, "head.embed", ENERGY);
        const feeds = m.VGroup(
          arrow([-5.6, 1.85], [-4.9, 1.55], PITCH, 2),
          arrow([-5.6, 1.3], [-4.9, 1.3], VOICE, 2),
          arrow([-5.6, 0.75], [-4.9, 1.05], ENERGY, 2),
          m
            .DashedLine([-5.6, 2.3], [-4.9, 1.7], { numDashes: 10 })
            .setStroke(DIM, { width: 2, opacity: 1 }),
        );
        const names = m.VGroup(
          label("pitch", PITCH, 16).moveTo([-6.1, 1.85]),
          label("voicing", VOICE, 16).moveTo([-6.15, 1.3]),
          label("energy", ENERGY, 16).moveTo([-6.15, 0.75]),
          label("state of B", DIM, 16).moveTo([-6.15, 2.35]),
        );
        s.play(m.FadeIn(embed), m.Create(feeds), m.FadeIn(names));
        embed = m.VGroup(embed, feeds, names);
      }),
      say`head.embed takes body B plus pitch, voicing and energy, from one hundred and ninety-five channels to two hundred and fifty-six.`,
      say`head.source_in takes the one thousand eight hundred and three source features, and brings them to two hundred and fifty-six as well.`,
      show`A second grey box labelled head.source_in fades in under the first. Three short violet and blue rails from the left (the source features of the last chapter) enter it.``20%`((s) => {
        sourceIn = block(-3.8, -0.6, 2.2, 1.1, "head.source_in", PHASE);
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
        s.play(m.FadeIn(sourceIn), m.FadeIn(rails), m.GrowArrow(into));
        sourceIn = m.VGroup(sourceIn, rails, into);
      }),
      say`Eight ConvNeXt blocks sit in the middle, two hundred and fifty-six channels wide, with seven hundred and sixty-eight inside.`,
      show`Eight thin grey blocks grow in a row at the centre, labelled ConvNeXt. Two arrows run into the row from embed above and source_in below.``40%`((s) => {
        const blocks = Array.from({ length: 8 }, (_, i) => {
          const x = -0.9 + i * 0.5;
          return greyBox(x, 0.35, 0.42, 2.2, 0.45);
        });
        trunk = m.VGroup(...blocks);
        const name = label("8 × ConvNeXt", INK, 20).moveTo([0.85, 1.75]);
        const a1 = arrow([-2.7, 1.3], [-1.15, 0.9], DIM, 2);
        const a2 = arrow([-2.7, -0.6], [-1.15, -0.2], DIM, 2);
        s.play(
          m.LaggedStart(...blocks.map((b) => m.FadeIn(b)), { lagRatio: 0.08, runTime: 2.5 }),
          m.FadeIn(name),
          m.GrowArrow(a1),
          m.GrowArrow(a2),
        );
        trunk = m.VGroup(trunk, name, a1, a2);
      }),
      say`A layer norm and head.out map two hundred and fifty-six channels back to one thousand eight hundred and three.`,
      show`A small grey box labelled head.out grows at the right of the ConvNeXt row.``40%`((s) => {
        out = block(3.8, 0.35, 1.5, 1.0, "head.out", DIM);
        const into = arrow([2.9, 0.35], [3.05, 0.35], DIM, 2);
        s.play(m.FadeIn(out), m.GrowArrow(into));
        out = m.VGroup(out, into);
      }),

      paragraph`For each bin the spectrum is magnitude times a learned phase correction times the source phasor, plus an aperiodic magnitude times a fixed hashed phase table; an inverse STFT with window twelve hundred and hop three hundred gives the wave; the head holds four million four hundred and fifty-two thousand three hundred and sixty-three parameters, with no noise input and no sampling.`({
        sources: [NOTES, ARCH, ADR, MODEL, CODE],
      }),
      say`For each bin, the head makes a magnitude and a small phase correction.`,
      show`Below the trunk, a schematic spectrum appears: a blue magnitude envelope over a row of violet phase ticks.``75%`((s) => {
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
        const magName = label("mag", ENERGY, 16).moveTo([-2.2, -1.0]);
        const phaseName = label("phase correction", PHASE, 16).moveTo([1.0, -2.45]);
        spectrum = m.VGroup(base, mag, ticks, magName, phaseName);
        s.play(m.Create(base), m.Create(mag), m.FadeIn(ticks), m.FadeIn(magName, phaseName));
      }),
      say`The output phase is that correction times the source phasor, so each harmonic follows F0.`,
      show`An amber source phasor arrow appears above the spectrum on the right, away from the mag label, and rotates once: the ticks lock to its angle.``75%`((s) => {
        const cx: m.Point = [5.2, -0.9];
        const phasor = arrow(cx, [cx[0]! + 0.55, cx[1]! + 0.35], PITCH, 3);
        const ring = m.Circle({ radius: 0.4 }).setStroke(PITCH, { width: 2, opacity: 0.7 }).moveTo(cx);
        const name = label("source phasor", PITCH, 16).moveTo([5.2, -0.2]);
        s.play(m.FadeIn(ring, name), m.GrowArrow(phasor));
        s.play(phasor.animate.rotate(Math.PI / 2, { aboutPoint: cx }));
        spectrum = m.VGroup(spectrum, phasor, ring, name);
      }),
      say`An aperiodic part, with a fixed hashed phase table, fills the sound between the harmonics.`,
      show`A faint violet hatch pattern fades in under the magnitude envelope: the aperiodic table, labelled aperiodic.``50%`((s) => {
        const hatch = m.VGroup(
          ...Array.from({ length: 10 }, (_, i) =>
            m
              .DashedLine([-1.4 + i * 0.45, -1.95], [-1.2 + i * 0.45, -1.35], { numDashes: 4 })
              .setStroke(PHASE, { width: 1.5, opacity: 0.55 }),
          ),
        );
        const name = label("aperiodic", PHASE, 16).moveTo([4.2, -1.6]);
        s.play(m.FadeIn(hatch), m.FadeIn(name));
        spectrum = m.VGroup(spectrum, hatch, name);
      }),
      say`An inverse STFT, window twelve hundred and hop three hundred, turns the spectrum into the wave.`,
      show`The spectrum and the trunk compress and become a green wave outline that draws left to right across the lower half of the frame. The left-side embed and source_in stay faintly.``100%`((s) => {
        const w = m.Polyline(...sinePoints(-2.5, 6.2, -2.2, 0.55, 6)).setStroke(WAVE, { width: 3.5, opacity: 1 });
        const wName = label("wave", WAVE, 22).moveTo([1.8, -2.95]);
        wave = m.VGroup(w, wName);
        s.play(m.FadeOut(spectrum, trunk, out, { targetPosition: [5.5, -2.2], scale: 0.15 }), m.Create(w, { runTime: 2 }), m.FadeIn(wName));
      }),

      paragraph`The export is one ONNX graph at opset seventeen: the inverse STFT is a transposed convolution with fixed weights; for convnext-src only the seeded source exports; CumSum runs the phase of the fundamental in float sixty-four; the export parity check accepts about fifty decibels for this head, against about one hundred and ten for the plain ConvNeXt head.`({
        sources: [NOTES, ARCH, ADR, MODEL],
      }),
      say`The release exports as one ONNX graph, at opset seventeen.`,
      show`A small grey badge labelled ONNX · opset 17 fades in above the wave, near the left.``40%`((s) => {
        const badge = greyBox(-1.2, 2.2, 2.8, 0.55, 0.35);
        const t = label("ONNX · opset 17", INK, 20).moveTo([-1.2, 2.2]);
        sizeLabel = m.VGroup(badge, t);
        s.play(m.FadeIn(sizeLabel));
      }),
      say`The inverse STFT is a transposed convolution with fixed weights, because ONNX has no inverse STFT operator.`,
      say`For the conv next source head, only the seeded source exports. The running phase of the fundamental uses CumSum in float sixty-four.`,
      say`The export parity check accepts about fifty decibels for this head, against about one hundred and ten for the plain ConvNeXt head.`,
      show`Two short labels fade in under the ONNX badge: about 50 dB for this head, and about 110 dB for the plain ConvNeXt head.``15%`((s) => {
        const a = label("~50 dB this head", ENERGY, 18).moveTo([2.6, 2.55]);
        const b = label("~110 dB plain ConvNeXt", DIM, 18).moveTo([2.6, 1.95]);
        s.play(m.FadeIn(a, b));
        sizeLabel = m.VGroup(sizeLabel, a, b);
      }),

      say`The head holds four million four hundred and fifty-two thousand three hundred and sixty-three parameters.`,
      show`The count four million four hundred and fifty-two thousand three hundred and sixty-three fades in above the wave as a small label on the head path, under the ONNX notes.``40%`((s) => {
        const count = label("4,452,363 parameters", INK, 22).moveTo([1.8, 1.2]);
        s.play(m.FadeIn(count));
        sizeLabel = m.VGroup(sizeLabel, count);
      }),
      say`There is no noise input and no sampling. The same tokens give the same wave.`,
      show`A second, identical green wave draws under the first, from a copy of the same path: same tokens, same wave.``75%`((s) => {
        const w2 = m.Polyline(...sinePoints(-2.5, 6.2, -2.2, 0.55, 6)).setStroke(WAVE, { width: 2.5, opacity: 0.45 }).shift([0, -0.85]);
        s.play(m.Create(w2, { runTime: 1.5 }));
      }),
    ];
  },
});
