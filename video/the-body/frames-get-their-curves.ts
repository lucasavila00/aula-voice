import { AulaChapter, m, say, show } from "@beff/aula";
import { paragraph } from "@beff/aula-method";

import { TOKEN, WAVE } from "../shared/look.ts";
import { arc, columns, FRAME_COLOR, FRAMES, frameValues, owner, slot, stateValues } from "./columns.ts";
import { LINE, wordCurves } from "./word.ts";

export default AulaChapter({
  id: "frames-get-their-curves",
  heading: say`Frames get their curves`,
  metaphor: "the row of twenty thin columns writes three curves, and the curves flow back into it.",
  camera: "push-in",
  timeline: () => {
    const frames = columns(
      owner.map((i) => stateValues[i] ?? []),
      LINE,
    );
    const done = columns(frameValues, LINE, FRAME_COLOR);
    const x = (i: number) => slot(LINE, i, FRAMES).x;
    const arcs = (color: string) =>
      m.VGroup(...[0, 3, 6, 9, 12, 15].flatMap((i) => [arc(x(i), x(i + 4), 1.8, 0.3, color), arc(x(i + 1), x(i + 2), 1.8, 0.3, color)]));
    const first = arcs(TOKEN);
    const second = arcs(WAVE);
    const { names, pitch, voicing, energy } = wordCurves();
    const lift = (mob: m.Mobject) => mob.copy().animate.moveTo([0.9, 0.95]).setOpacity(0);
    return [
      paragraph`The frames look at each other through two more blocks.`({
        sources: ["../README.md", "../src/aula_voice/model.py"],
      }),
      say`Now the frames look at each other, as the tokens did.`,
      show`the twenty thin columns of "bread" are on screen, and arcs grow over them``60%`((s) => {
        s.play(m.FadeIn(frames));
        s.play(m.LaggedStart(...first.split().map((a) => m.Create(a)), { lagRatio: 0.1 }));
      }),
      say`Two blocks do this, with the same attention and the same kind of convolution.`,

      paragraph`Each frame gives three numbers: pitch, voicing and energy.`({
        sources: ["../README.md", "../src/aula_voice/model.py", "shared/curves.json"],
      }),
      say`Each frame then gives three numbers.`,
      show`the arcs leave, and the names of three empty rows come in under the columns``40%`((s) => {
        s.play(m.FadeOut(first), m.FadeIn(names));
      }),
      say`They are its pitch, its voicing and its energy.`,
      show`the three curves of "bread" are drawn from left to right, each point under its frame``80%`((s) => {
        s.play(m.Create(pitch), m.FadeIn(voicing), m.Create(energy), { runTime: 2 });
      }),

      paragraph`The three curves go back into the frames, and five blocks read both.`({
        sources: ["../README.md", "../src/aula_voice/model.py", "the-body/body.json"],
      }),
      say`The model adds these numbers back into the frames.`,
      show`copies of the three curves rise into the columns and fade there``70%`((s) => {
        s.play(lift(pitch), lift(voicing), lift(energy), { runTime: 1.5 });
      }),
      say`Five more blocks read the frames again, this time with their pitch, voicing and energy.`,
      show`white arcs grow over the columns, and the cells of the columns change from blue to white``70%`((s) => {
        s.play(m.LaggedStart(...second.split().map((a) => m.Create(a)), { lagRatio: 0.1 }));
        s.play(m.ReplacementTransform(frames, done));
      }),
    ];
  },
});
