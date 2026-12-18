import { AulaChapter, m, say, show } from "@beff/aula";

import {
  arrow,
  DIM,
  FAINT,
  greyBox,
  INK,
  label,
  paragraph,
  PHASE,
  PITCH,
  WAVE,
  sinePoints,
} from "./kit.ts";

const NOTES = "03-the-head/notes.md";
const MODEL = "../docs/model.md";
const CODE = "../src/aula_voice/model.py";

export default AulaChapter({
  id: "in-short",
  heading: say`Why this machine`,
  metaphor:
    "one causal chain: voiced speech is nearly periodic, so lock phase to pitch, let the trunk edit a spectrum, and let an inverse STFT lay the samples — the same tokens give the same wave.",
  camera: "off",
  timeline: () => {
    let chain: m.Mobject;

    return [
      paragraph`Voiced speech is nearly periodic. A harmonic source locked to F0 keeps each partial's phase coherent from frame to frame. Without that lock, the trunk would have to invent phase per bin, and small errors would smear the high harmonics across the hop.`({
        sources: [NOTES, CODE, MODEL],
      }),
      say`Voiced speech is nearly periodic.`,
      show`An amber chip labelled harmonic source fades in on the left, with a short note: phase locked to F0.``40%`((s) => {
        const box = greyBox(-4.2, 1.2, 3.6, 1.4, 0.25);
        const t = label("harmonic source", PITCH).moveTo([-4.2, 1.45]);
        const d = label("phase locked to F0", DIM).moveTo([-4.2, 0.9]);
        chain = m.VGroup(box, t, d);
        s.play(m.FadeIn(chain));
      }),
      say`Without that lock, the trunk would invent phase per bin, and small errors would smear the high harmonics.`,
      show`A dim note under the chip: lock first, then edit.``25%`((s) => {
        const tip = label("lock first, then edit", DIM).moveTo([-4.2, 0.15]);
        s.play(m.FadeIn(tip));
        chain = m.VGroup(chain, tip);
      }),

      paragraph`So the trunk does not predict a raw waveform. It predicts a magnitude and a small phase correction on top of the source phase, plus an aperiodic magnitude for breath and noise between the lines.`({
        sources: [NOTES, CODE, MODEL],
      }),
      say`So the trunk does not predict a raw waveform.`,
      show`An arrow grows into a centre chip: magnitude + phase Δ + aperiodic.``40%`((s) => {
        const a = arrow([-2.35, 1.2], [-1.35, 1.2], DIM, 3);
        const box = greyBox(0.9, 1.2, 4.3, 1.8, 0.25);
        const t = label("spectrum edit", INK).moveTo([0.9, 1.7]);
        const d = label("magnitude · phase Δ", PHASE).moveTo([0.9, 1.2]);
        const d2 = label("aperiodic", PHASE).moveTo([0.9, 0.7]);
        const mid = m.VGroup(a, box, t, d, d2);
        s.play(m.GrowArrow(a), m.FadeIn(box, t, d, d2));
        chain = m.VGroup(chain, mid);
      }),
      say`It predicts a magnitude and a small phase correction on the source, plus an aperiodic magnitude for breath and noise.`,

      paragraph`An inverse STFT already knows how to turn that spectrum into samples: window six hundred, hop three hundred, overlap-add. The aperiodic noise is a fixed hash of the sample index, so the same tokens give the same wave.`({
        sources: [NOTES, CODE, MODEL],
      }),
      say`An inverse STFT already knows how to turn that spectrum into samples.`,
      show`An arrow grows into a green wave on the right: iSTFT → 300 samples.``50%`((s) => {
        const a = arrow([3.15, 1.2], [4.2, 1.2], WAVE, 3);
        const w = m.VMobject().setPointsAsCorners(sinePoints(4.3, 6.5, 1.2, 0.4, 3)).setStroke(WAVE, { width: 3, opacity: 1 });
        const name = label("iSTFT → 300", WAVE).moveTo([5.4, -0.35]);
        s.play(m.GrowArrow(a), m.Create(w), m.FadeIn(name));
        chain = m.VGroup(chain, a, w, name);
      }),
      say`The aperiodic noise is a fixed hash of the sample index, so the same tokens give the same wave.`,
      show`A second identical green wave draws under the first. A note under the chain: same tokens → same wave.``40%`((s) => {
        const w2 = m.VMobject().setPointsAsCorners(sinePoints(4.3, 6.5, 1.2, 0.4, 3))
          .setStroke(WAVE, { width: 2.5, opacity: 0.45 })
          .shift([0, -0.7]);
        const note = label("same tokens → same wave", DIM).moveTo([0.5, -1.0]);
        s.play(m.Create(w2), m.FadeIn(note));
      }),

      paragraph`In one line: body input and curves in, harmonic source from pitch, STFT features into a ConvNeXt trunk, spectrum out, inverse STFT to three hundred samples per frame at twenty-four kilohertz.`({
        sources: [NOTES, CODE, MODEL],
      }),
      say`The body input and the curves go in, and the source comes from pitch. The trunk edits the spectrum, and the inverse STFT writes the wave.`,
      show`A dim recap strip across the bottom: 192+3 → source → 301 bins → trunk → 300 samples.``30%`((s) => {
        const strip = label("192+3 → source → 301 bins → trunk → 300 samples", DIM).moveTo([0.5, -1.6]);
        s.play(m.FadeIn(strip));
      }),
    ];
  },
});
