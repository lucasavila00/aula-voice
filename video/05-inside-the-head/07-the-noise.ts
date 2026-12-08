import { defineChapter, embed, m, say, show } from "@beff/aula";

import {
  binAxis,
  binCurve,
  type Box,
  DIM,
  frameMarker,
  frameStrip,
  H,
  label,
  LEVEL,
  NOISE,
  paragraph,
  sampleTrace,
  WAVE,
  waveOutline,
} from "./kit.ts";

const NOTES = "05-inside-the-head/notes.md";
const DATA = "05-inside-the-head/head.json";
const MODEL = "../src/aula_voice/model.py";
const TRACE = "../src/aula_voice/head_inside.py";

export default defineChapter({
  heading: "The aperiodic part",
  metaphor: "a ribbon of noise samples, cut by the frame's window and laid over the frequency axis",
  camera: "drift",
  rows: () => {
    // The bin axis (one log scale for every curve of this chapter) and the frame strip.
    const bins: Box = { left: -5.3, right: 5.5, bottom: -0.55, top: 2.45 };
    const strip: Box = { left: -5.3, right: 5.5, bottom: -3.6, top: -1.75 };
    const trace: Box = { left: -5.3, right: 5.5, bottom: 1.35, top: 2.75 };
    const LO = -3; // 0.001
    const HI = 1.5; // about 32
    const logs = (values: readonly number[]): number[] => values.map((v) => Math.log10(Math.max(v, 1e-3)));
    const curve = (values: readonly number[], color: m.Color): m.Mobject => binCurve(logs(values), bins, LO, HI, color, 3);
    const yOf = (v: number): number => bins.bottom + ((bins.top - bins.bottom) * (Math.log10(v) - LO)) / (HI - LO);
    const tokenTop = strip.bottom + (strip.top - strip.bottom) * 0.25;
    const outlineBox: Box = { ...strip, bottom: tokenTop + 0.08 };

    let noiseLine: m.Mobject;
    let noiseTag: m.Mobject;
    let axis: m.Mobject;
    let coral: m.Mobject;
    let blue: m.Mobject;
    let coralTag: m.Mobject;
    let blueTag: m.Mobject;
    let frameTag: m.Mobject;
    let marker: m.Mobject;
    let green: m.Mobject;
    let aper: m.Mobject;
    let greenTag: m.Mobject;
    let aperTag: m.Mobject;
    /** Rounds as notes.md does: half up, on the value of head.json in thousandths. */
    const round = (v: number, digits: number): string => (Math.round(Math.round(v * 1000) / 10 ** (3 - digits)) / 10 ** digits).toFixed(digits);

    return [
      paragraph`The aperiodic part starts from a noise in time that is a fixed function of the sample index.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`The aperiodic part starts from a noise in time.`,
      show`A coral line of the real 600 noise samples in the window of frame 66 draws across the upper middle.``100%`((s) => {
        noiseLine = sampleTrace(H.noise.samples, trace, 1.8, NOISE, 1.5);
        noiseTag = label(`noise · ${H.noise.samples.length} samples · frame ${H.noise.frame}`, NOISE, 18).moveTo([0, 3.0]);
        s.play(m.FadeIn(noiseTag));
        s.play(m.Create(noiseLine), { runTime: 3 });
      }),
      say`Each sample comes from a hash of its own index, hash32, so every run gives the same noise.`,

      paragraph`The STFT of the noise, scaled to a mean power of one in each bin, is multiplied by the exponential of the aperiodic number and added to the harmonic part.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`An STFT with the frame's window turns the noise into bins, each with a mean power of one.`,
      show`The coral noise line folds down into a coral curve of the real noise magnitude of each bin over the bin axis.``60%`((s) => {
        axis = m.VGroup(binAxis(bins), m.Line([bins.left, bins.bottom], [bins.left, bins.top]).setStroke(DIM, { width: 2, opacity: 1 }));
        for (const [v, text] of [
          [0.001, "0.001"],
          [0.1, "0.1"],
          [10, "10"],
        ] as const) {
          axis.add(m.Line([bins.left - 0.08, yOf(v)], [bins.left, yOf(v)]).setStroke(DIM, { width: 2, opacity: 1 }));
          axis.add(label(text, DIM, 14).moveTo([bins.left - 0.42, yOf(v)]));
        }
        axis.add(label("magnitude (log)", DIM, 14).moveTo([bins.left + 0.9, bins.top + 0.2]));
        coral = curve(H.noise.row_magnitude, NOISE);
        coralTag = label("noise, per bin", NOISE, 18).moveTo([3.6, yOf(12)]);
        s.play(m.FadeIn(axis));
        s.play(m.ReplacementTransform(noiseLine, coral), m.FadeOut(noiseTag), m.FadeIn(coralTag), { runTime: 1.5 });
      }),
      say`The head scales each bin by the exponential of its aperiodic number, and adds it to the harmonic part.`,
      show`The coral curve sinks to the real aperiodic magnitudes of frame 66, close to the axis, and a blue curve of the real harmonic magnitudes appears above it.``50%`((s) => {
        const sunk = curve(H.output.vowel.aperiodic_magnitude, NOISE);
        const sunkTag = label("aperiodic", NOISE, 16).moveTo([-6.2, yOf(0.001) + 0.4]);
        s.play(m.ReplacementTransform(coral, sunk), m.FadeOut(coralTag), m.FadeIn(sunkTag), { runTime: 1.5 });
        coral = sunk;
        coralTag = sunkTag;
        blue = curve(H.output.vowel.harmonic_magnitude, LEVEL);
        blueTag = label("harmonic", LEVEL, 18).moveTo([4.4, bins.top + 0.2]);
        frameTag = label(`frame ${H.frames.vowel}`, DIM, 18).moveTo([0, bins.top + 0.2]);
        s.play(m.Create(blue), m.FadeIn(blueTag, frameTag), { runTime: 1.5 });
      }),

      paragraph`In this release the aperiodic part stays small over the whole sentence, and the high bins of the s get their level from the harmonic part.`({
        sources: [NOTES, DATA, TRACE],
      }),
      say`The aperiodic part of the wave peaks at about two hundredths, and the whole wave at about seven tenths.`,
      show`The frame strip appears at the bottom with two outlines: the green outline of the whole wave, and the coral outline of the aperiodic part, almost flat.``60%`((s) => {
        const whole = frameStrip(strip);
        green = whole.submobjects[1]!;
        aper = waveOutline(outlineBox, H.curves.peak_aperiodic, NOISE);
        const peak = Math.max(...H.curves.peak);
        const peakA = Math.max(...H.curves.peak_aperiodic);
        greenTag = label(`whole wave · peak ${round(peak, 2)}`, WAVE, 16).moveTo([-2.6, strip.top + 0.28]);
        aperTag = label(`aperiodic · peak ${round(peakA, 3)}`, NOISE, 16).moveTo([2.6, strip.top + 0.28]);
        const tags = m.VGroup(greenTag, aperTag);
        s.play(m.FadeIn(whole), m.FadeIn(tags));
        s.play(m.FadeIn(aper));
      }),
      say`In the s of "steps," the harmonic part gives the level of the bins above six thousand hertz.`,
      show`A white outline marks frame 82 on the strip; on the bin axis the curves change to frame 82: a tall blue curve on the right of the amber lines, and the coral curve one to two decades under the blue curve.``60%`((s) => {
        marker = frameMarker(strip, H.frames.s);
        s.play(m.Create(marker));
        const a = H.output.s;
        const newBlue = curve(a.harmonic_magnitude, LEVEL);
        const newCoral = curve(a.aperiodic_magnitude, NOISE);
        const newTag = label(`frame ${H.frames.s}`, DIM, 18).moveTo([0, bins.top + 0.2]);
        s.play(
          m.ReplacementTransform(blue, newBlue),
          m.ReplacementTransform(coral, newCoral),
          m.FadeOut(frameTag),
          m.FadeIn(newTag),
          { runTime: 1.5 },
        );
        blue = newBlue;
        coral = newCoral;
        frameTag = newTag;
      }),

      paragraph`The clips of the sentence play in turn: the whole wave, the harmonic part alone and the aperiodic part alone.`({
        sources: [NOTES, TRACE],
      }),
      say`Here is the whole wave of the head.`,
      show`The white outline on the strip widens to cover the whole sentence.``25%`((s) => {
        const wide = frameMarker(strip, H.view[0], H.view[1]);
        s.play(m.ReplacementTransform(marker, wide));
        marker = wide;
      }),
      embed`The clip head-whole.wav, 1.8 seconds: the whole wave of the sentence, while the strip with both outlines stays on screen.`("samples/head-whole.wav"),
      say`Here is the harmonic part alone.`,
      show`The coral outline of the aperiodic part dims on the strip; the green outline of the whole wave stays.``25%`((s) => {
        s.play(aper.animate.setStroke(NOISE, { width: 1.5, opacity: 0.15 }).setFill(NOISE, { opacity: 0.05 }), aperTag.animate.setOpacity(0.25));
      }),
      embed`The clip head-harmonic.wav, 1.8 seconds: the harmonic part alone, while the strip stays on screen.`("samples/head-harmonic.wav"),
      say`And here is the aperiodic part alone.`,
      show`The coral outline of the aperiodic part comes back, and the green outline of the whole wave dims.``25%`((s) => {
        s.play(
          aper.animate.setStroke(NOISE, { width: 1.5, opacity: 1 }).setFill(NOISE, { opacity: 0.5 }),
          green.animate.setStroke(WAVE, { width: 1.5, opacity: 0.15 }).setFill(WAVE, { opacity: 0.05 }),
          aperTag.animate.setOpacity(1),
          greenTag.animate.setOpacity(0.25),
        );
      }),
      embed`The clip head-aperiodic.wav, 1.8 seconds: the aperiodic part alone, while the strip stays on screen.`("samples/head-aperiodic.wav"),
    ];
  },
});
