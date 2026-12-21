import { AulaChapter, m, say, show } from "@beff/aula";
import { paragraph } from "@beff/aula-method";

import { label, PITCH } from "../shared/look.ts";
import { pitchY, plain } from "../shared/speech.ts";
import { band, curvesOf, names, NEAR, ROWS, stripRow } from "./rows.ts";

const guide = (hz: number) => {
  const y = pitchY(hz, ROWS.pitch, NEAR.low, NEAR.high);
  const line = m.DashedLine([ROWS.pitch.left, y], [5.2, y], { color: PITCH, strokeWidth: 2 }).setStroke(PITCH, { opacity: 0.6 });
  return m.VGroup(line, label(`${hz} Hz`, PITCH, 28).moveTo([6.0, y]));
};

export default AulaChapter({
  id: "three-curves",
  heading: say`Three curves`,
  metaphor: "a score over the strip of tokens: pitch, voicing and energy as three rows on one time line.",
  camera: "breathe",
  timeline: () => {
    const name = names();
    const tokens = stripRow();
    const { pitch, voicing, energy } = curvesOf(plain);
    const guides = m.VGroup(guide(240), guide(150));
    const gap = band(30, 5, 0.6, 2.9);
    const dip = band(64, 6, -0.75, 0.5);
    return [
      paragraph`The model writes three values for each frame, and the first is pitch.`({
        sources: ["../README.md", "../src/aula_voice/model.py", "shared/curves.json"],
      }),
      say`On this time line, the model writes three values for each frame.`,
      show`the strip of tokens comes in at the bottom, and three empty rows get their names above it``40%`((s) => {
        s.play(m.FadeIn(tokens, name.strip));
        s.play(m.FadeIn(name.pitch, name.voicing, name.energy));
      }),
      say`The first is pitch, which is how high the voice is.`,
      show`the pitch curve is drawn from left to right in the top row``70%`((s) => {
        s.play(m.Create(pitch, { runTime: 2 }));
      }),
      say`In this sentence, it moves between about one hundred fifty and two hundred forty hertz.`,
      show`two dashed lines mark the top and the bottom of the curve, at 240 Hz and 150 Hz``40%`((s) => {
        s.play(m.FadeIn(guides));
      }),

      paragraph`Voicing is a yes or a no for each frame.`({
        sources: ["../src/aula_voice/model.py", "../docs/model.md", "shared/curves.json"],
      }),
      say`The second is voicing, a yes or a no for each frame.`,
      show`purple bars grow in the second row, under each piece of the pitch curve``60%`((s) => {
        s.play(m.FadeOut(guides));
        s.play(m.LaggedStart(...voicing.split().map((bar) => m.GrowFromEdge(bar, m.LEFT)), { lagRatio: 0.3 }));
      }),
      say`A vowel is voiced, and a sound like s or f is not.`,
      show`a grey band covers the gap in the bars and in the curve at the s of "keeps"``40%`((s) => {
        s.play(m.FadeIn(gap));
      }),
      say`So the picture draws the pitch only where the voice is on.`,

      paragraph`Energy is the loudness of each frame.`({
        sources: ["../src/aula_voice/model.py", "shared/curves.json"],
      }),
      say`The third is energy, the loudness of each frame.`,
      show`the band leaves, and the green curve is drawn in the third row``60%`((s) => {
        s.play(m.FadeOut(gap));
        s.play(m.Create(energy, { runTime: 2 }));
      }),
      say`It drops sharply just before the b of bread.`,
      show`a grey band marks the deep dip of the energy curve``40%`((s) => {
        s.play(m.FadeIn(dip));
      }),
    ];
  },
});
