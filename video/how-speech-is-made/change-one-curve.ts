import { AulaChapter, embed, m, say, show } from "@beff/aula";
import { paragraph } from "@beff/aula-method";

import { DIM, part, WAVE } from "../shared/look.ts";
import flatClip from "../shared/samples/main-pitch-flat.wav";
import octaveClip from "../shared/samples/main-pitch-octave-up.wav";
import { flatPitch, octaveUp, plain } from "../shared/speech.ts";
import { curvesOf, names, pitchOf, ROWS, waveRow, WIDE } from "./rows.ts";

export default AulaChapter({
  id: "change-one-curve",
  heading: say`Change one curve`,
  metaphor: "the score with one row moved by hand, and the wave under it that follows.",
  camera: "breathe",
  timeline: () => {
    const name = names();
    const { pitch, voicing, energy } = curvesOf(plain);
    const head = part("head", [0.8, -1.4], 2.6, 0.7, WAVE);
    const waveform = waveRow(plain).shift([0, -0.25]);
    name.wave.shift([0, -0.25]);
    const own = pitchOf(plain, WIDE);
    const ghost = pitchOf(plain, WIDE, DIM);
    const flat = pitchOf(flatPitch, WIDE);
    const high = pitchOf(octaveUp, WIDE);
    const flatWave = waveRow(flatPitch).shift([0, -0.25]);
    const highWave = waveRow(octaveUp).shift([0, -0.25]);
    const plainAgain = waveRow(plain).shift([0, -0.25]);
    const back = pitchOf(plain, WIDE);
    return [
      paragraph`The head writes the wave from the frames and the three curves.`({
        sources: ["../README.md", "../src/aula_voice/model.py", "shared/curves.json"],
      }),
      say`The last part of the model is the head.`,
      show`the three rows stand over a box with the name "head"``50%`((s) => {
        s.play(m.FadeIn(name.pitch, name.voicing, name.energy, pitch, voicing, energy));
        s.play(m.FadeIn(head));
      }),
      say`It reads the time line with its three curves, and it writes the wave.`,
      show`the wave comes out of the box and fills the row at the bottom, from left to right``70%`((s) => {
        s.play(m.FadeOut(head, { shift: m.mul(m.DOWN, 0.3) }));
        s.play(m.FadeIn(name.wave), m.Create(waveform, { runTime: 2 }));
      }),

      paragraph`With the pitch at one flat value, the head writes another wave.`({
        sources: ["../src/aula_voice/samples.py", "shared/curves.json"],
      }),
      say`Now move one curve by hand, before the head reads it.`,
      show`the scale of the pitch row shrinks to make room above, and a grey copy of the curve stays behind it``40%`((s) => {
        s.play(m.ReplacementTransform(pitch, own));
        s.add(ghost, own);
      }),
      say`Every voiced frame gets the same pitch, the mean of the sentence.`,
      show`the amber curve flattens to one level over its grey copy, and the wave changes``60%`((s) => {
        s.play(m.ReplacementTransform(own, flat));
        s.play(m.ReplacementTransform(waveform, flatWave));
      }),
      say`This is the sentence with the flat pitch.`,
      embed`the clip with the flat pitch plays over the rows`(flatClip),

      paragraph`With the pitch one octave higher, the shape of the curve stays and its values double.`({
        sources: ["../src/aula_voice/samples.py", "shared/curves.json"],
      }),
      say`Next, the curve gets its shape back, and it moves up by one octave.`,
      show`the flat amber line takes the shape of the grey copy again, above it``60%`((s) => {
        s.play(m.ReplacementTransform(flat, high));
        s.play(m.ReplacementTransform(flatWave, highWave));
      }),
      say`An octave doubles the pitch of each voiced frame.`,
      show`arrows go up from the grey curve to the amber curve, all of one length``50%`((s) => {
        const lift = (ROWS.pitch.top - ROWS.pitch.bottom) / 2;
        const arrows = [0, 3, 4, 6].flatMap((i) => {
          const at = ghost.split()[i]?.getCenter();
          return at ? [m.Arrow(at, [at[0], at[1] + lift], { buff: 0.12, color: DIM, strokeWidth: 4 })] : [];
        });
        const group = m.VGroup(...arrows);
        s.play(m.LaggedStart(...arrows.map((a) => m.GrowArrow(a)), { lagRatio: 0.3 }));
        s.play(m.FadeOut(group));
      }),
      say`This is the sentence one octave up.`,
      embed`the clip with the higher pitch plays over the rows`(octaveClip),

      paragraph`Only one input changed, so the pitch alone made the difference.`({
        sources: ["../src/aula_voice/samples.py", "shared/curves.json"],
      }),
      say`The lengths, the voicing and the energy did not move in either clip.`,
      show`the purple bars and the green curve grow a little and settle back``40%`((s) => {
        s.play(m.Indicate(m.VGroup(voicing, energy), { scaleFactor: 1.03, color: "#FFFFFF" }));
      }),
      say`The pitch curve alone changed the wave.`,
      show`the amber curve falls back onto its grey copy, and the first wave returns``70%`((s) => {
        s.play(m.ReplacementTransform(high, back));
        s.play(m.ReplacementTransform(highWave, plainAgain));
      }),
    ];
  },
});
