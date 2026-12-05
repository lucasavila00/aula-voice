import { defineChapter, m, say, show } from "@beff/aula";

import { arrow, chip, DIM, ENERGY, INK, label, paragraph, PITCH, TOKEN, VOICE } from "./kit.ts";

const NOTES = "02-the-body/notes.md";
const CODE = "../src/aula_voice/model.py";
const MODEL = "../docs/model.md";
const V1 = "01-how-speech-is-made/notes.md";

export default defineChapter({
  heading: "Frame transformer A",
  metaphor: "a stack that reads the frame strip and writes three curves: pitch, voicing and energy.",
  rows: () => {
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
              .moveTo([-4.5 + i * 0.95, 1.5]),
          ),
        );
        const arcs = m.VGroup(
          ...Array.from({ length: 8 }, (_, i) => {
            const x0 = -4.5 + i * 0.95;
            return m.ArcBetweenPoints([x0 + 0.35, 1.75], [x0 + 1.55, 1.75], {
              angle: Math.PI * 0.55,
              color: DIM,
              strokeWidth: 2,
            });
          }),
        );
        const tip = label("each frame looks at its neighbours", DIM, 18).moveTo([0, 0.7]);
        stack = m.VGroup(boxes, arcs, tip);
        s.play(m.FadeIn(boxes), m.Create(arcs), m.FadeIn(tip));
      }),
      say`So neighbouring sounds share context, and the curves do not jump without reason.`,

      paragraph`Frame transformer A reads the Expand timeline and predicts the three curves video one drew: pitch, voicing and energy — one value of each for every frame. Pitch is how high the voice is, as log F0 against two hundred hertz. Voicing is yes or no. Energy is how loud the frame is.`({
        sources: [NOTES, CODE, MODEL, V1],
      }),
      say`Frame transformer A reads the Expand timeline and predicts the three curves from video one.`,
      show`A grey box labelled frame transformer A grows under the strip. Three coloured arrows leave it.``50%`((s) => {
        const box = chip("frame transformer A", "prosody curves", 0, -0.4, INK);
        const a1 = arrow([0, -1.1], [-3.2, -2.2], PITCH, 2);
        const a2 = arrow([0, -1.1], [0, -2.2], VOICE, 2);
        const a3 = arrow([0, -1.1], [3.2, -2.2], ENERGY, 2);
        curves = m.VGroup(box, a1, a2, a3);
        s.play(m.FadeIn(box), m.GrowArrow(a1), m.GrowArrow(a2), m.GrowArrow(a3));
      }),
      say`Pitch: how high the voice is, as log F0 against two hundred hertz. F0 is the fundamental frequency.`,
      show`An amber chip: pitch.``25%`((s) => {
        const c = chip("pitch", "log F0 / 200 Hz", -3.2, -2.6, PITCH);
        s.play(m.FadeIn(c));
        curves = m.VGroup(curves, c);
      }),
      say`Voicing: yes or no for each frame. Energy: how loud the frame is.`,
      show`A teal chip and a blue chip fade in.``40%`((s) => {
        const v = chip("voicing", "0 or 1", 0, -2.6, VOICE);
        const e = chip("energy", "loudness", 3.2, -2.6, ENERGY);
        s.play(m.FadeIn(v, e));
        curves = m.VGroup(curves, v, e);
      }),
      say`Video one called this step \"the model predicts three curves.\" That model step is frame transformer A.`,
    ];
  },
});
