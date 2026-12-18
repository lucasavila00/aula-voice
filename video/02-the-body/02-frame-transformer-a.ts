import { AulaChapter, m, say, show } from "@beff/aula";

import { arrow, chip, DIM, ENERGY, INK, label, paragraph, PITCH, TOKEN, VOICE } from "./kit.ts";

const NOTES = "02-the-body/notes.md";
const CODE = "../src/aula_voice/model.py";
const MODEL = "../docs/model.md";

export default AulaChapter({
  id: "frame-transformer-a",
  heading: say`Frame transformer A`,
  metaphor: "a stack that reads the frame strip and writes three curves: pitch, voicing and energy.",
  camera: "off",
  timeline: () => {
    let stack: m.Mobject;
    let curves: m.Mobject;

    return [
      paragraph`A frame transformer is a stack where each frame looks at its neighbours in the timeline, so neighbouring sounds share context and the curves do not jump frame by frame without reason.`({
        sources: [NOTES, CODE, MODEL],
      }),
      say`A frame transformer is a stack where each frame looks at its neighbours in the timeline.`,
      show`A row of thin frame boxes fades in. Soft grey arcs link each box to its neighbours.``50%`((s) => {
        const boxes = m.VGroup(
          ...Array.from({ length: 10 }, (_, i) =>
            m
              .Rectangle({ width: 0.7, height: 0.5 })
              .setStroke(TOKEN, { width: 1.5, opacity: 1 })
              .setFill(TOKEN, { opacity: 0.25 })
              .moveTo([-4.5 + i * 0.95, 2.05]),
          ),
        );
        const arcs = m.VGroup(
          ...Array.from({ length: 8 }, (_, i) => {
            const x0 = -4.5 + i * 0.95;
            return m.ArcBetweenPoints([x0 + 0.35, 2.3], [x0 + 1.55, 2.3], {
              angle: -Math.PI * 0.55,
              color: DIM,
              strokeWidth: 2,
            });
          }),
        );
        const tip = label("each frame looks at its neighbours", DIM).moveTo([0, 1.25]);
        stack = m.VGroup(boxes, arcs, tip);
        s.play(m.FadeIn(boxes), m.Create(arcs), m.FadeIn(tip));
      }),
      say`So neighbouring sounds share context, and the curves do not jump without reason.`,

      paragraph`Frame transformer A reads the Expand timeline and predicts three curves: pitch, voicing and energy — one value of each for every frame.`({
        sources: [NOTES, CODE, MODEL],
      }),
      say`Frame transformer A reads the Expand timeline and predicts three curves: pitch, voicing and energy.`,
      show`A grey box labelled frame transformer A grows under the strip. Three coloured arrows leave it.``50%`((s) => {
        const box = chip("frame transformer A", "three curves", 0, 0.35, INK);
        const a1 = arrow([0, -0.25], [-3.6, -0.75], PITCH, 2);
        const a2 = arrow([0, -0.25], [0, -0.75], VOICE, 2);
        const a3 = arrow([0, -0.25], [3.6, -0.75], ENERGY, 2);
        curves = m.VGroup(box, a1, a2, a3);
        s.play(m.FadeIn(box), m.GrowArrow(a1), m.GrowArrow(a2), m.GrowArrow(a3));
      }),

      paragraph`Pitch is how high the voice is, as log F0 against two hundred hertz. Voicing is yes or no. Energy is how loud the frame is.`({
        sources: [NOTES, CODE, MODEL],
      }),
      say`Pitch is how high the voice is. The model writes it as log F0, the fundamental frequency, against two hundred hertz.`,
      show`An amber chip: pitch.``25%`((s) => {
        const c = chip("pitch", "log F0 / 200 Hz", -3.6, -1.35, PITCH);
        s.play(m.FadeIn(c));
        curves = m.VGroup(curves, c);
      }),
      say`Voicing is a yes or no for each frame, and energy is how loud the frame is.`,
      show`A teal chip and a blue chip fade in.``40%`((s) => {
        const v = chip("voicing", "0 or 1", 0, -1.35, VOICE);
        const e = chip("energy", "loudness", 3.6, -1.35, ENERGY);
        s.play(m.FadeIn(v, e));
        curves = m.VGroup(curves, v, e);
      }),
    ];
  },
});
