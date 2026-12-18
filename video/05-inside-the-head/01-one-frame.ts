import { AulaChapter, m, say, show } from "@beff/aula";

import {
  type Box,
  channelColumn,
  DIM,
  FRAME,
  frameMarker,
  frameStrip,
  H,
  INK,
  label,
  LEVEL,
  paragraph,
  PITCH,
  stripX,
  TOKEN,
  VOICE,
} from "./kit.ts";

const NOTES = "05-inside-the-head/notes.md";
const DATA = "05-inside-the-head/head.json";
const MODEL = "../src/aula_voice/model.py";

export default AulaChapter({
  id: "one-frame",
  heading: say`One frame goes in`,
  metaphor: "one column of numbers cut out of the sentence strip and fed into the machine from the left",
  camera: "push-in",
  timeline: () => {
    // The frame strip across the upper half.
    const strip: Box = { left: -6.2, right: 6.2, bottom: 1.1, top: 2.85 };
    const x0 = stripX(strip, FRAME);
    const x1 = stripX(strip, FRAME + 1);

    // The seven input columns (frames 63 to 69) in the lower left: one value scale for all of them.
    const SCALE = 1.0;
    const HALF = 0.38;
    const GAP = 0.82;
    const CX = -3.6;
    const TOP = -0.2;
    const BODY_BOTTOM = -2.85;
    const SLOT = 0.28;
    const first = H.input.frame - 3;
    const colX = (k: number): number => CX + (k - 3) * GAP;
    const condColors = [PITCH, VOICE, LEVEL];
    const condY = (j: number): number => BODY_BOTTOM - 0.08 - (j + 0.5) * SLOT;
    const body = (k: number): m.Mobject => channelColumn(H.input.hidden[k]!, colX(k), BODY_BOTTOM, TOP, SCALE, TOKEN, HALF);
    const cond = (k: number): m.Mobject =>
      m.VGroup(
        ...H.input.condition[k]!.map((v, j) =>
          m.VGroup(
            channelColumn([v], colX(k), condY(j) - SLOT / 2, condY(j) + SLOT / 2, SCALE, condColors[j]!, HALF),
            // A dot on the zero line, so that a value near zero is still visible.
            m.Dot([colX(k), condY(j)], { radius: 0.045, color: condColors[j]! }),
          ),
        ),
      );

    // The point where the seven columns meet, and the output column of the input layer.
    const point: m.Point = [1.4, TOP - 0.6];
    const OUT_X = 3.1;

    /** A thin grey bracket from `a` to `b` at height `y`, its ends pointing by `dy`. */
    const bracket = (a: number, b: number, y: number, dy: number): m.Mobject =>
      m.VGroup(
        m.Line([a, y], [b, y]).setStroke(DIM, { width: 2, opacity: 1 }),
        m.Line([a, y], [a, y + dy]).setStroke(DIM, { width: 2, opacity: 1 }),
        m.Line([b, y], [b, y + dy]).setStroke(DIM, { width: 2, opacity: 1 }),
      );

    let marker: m.Mobject;
    let bodyTag: m.Mobject;
    let condTags: m.Mobject;
    // The tags of the input sit next to the single column, then right of all seven.
    const NEAR_X = colX(3) + HALF + 0.85;
    const FAR_X = 0.1;
    const columns: m.Mobject[] = [];

    return [
      paragraph`The head of the narrator model makes the wave of a sentence one frame at a time.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`This is the sentence "At about eight steps a second," spoken by the released narrator model.`,
      show`The frame strip draws from left to right across the upper half: violet token boxes at the bottom and the green outline of the real wave above them.``100%`((s) => {
        const sentence = frameStrip(strip);
        const tag = label(H.sentence, INK, 20).moveTo([0, strip.top + 0.3]);
        s.play(m.FadeIn(tag));
        s.play(m.Create(sentence), { runTime: 3 });
      }),
      say`Its last part, the head, makes the wave one frame at a time.`,

      paragraph`The video follows one frame of twelve and a half milliseconds, in the vowel of "eight."`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`This video follows one frame in the vowel of "eight."`,
      show`A white outline marks frame 66 on the strip, in the vowel of "eight".``25%`((s) => {
        marker = frameMarker(strip);
        const tag = label(`frame ${FRAME}`, INK, 18).moveTo([x0 - 0.7, strip.bottom - 0.3]);
        s.play(m.Create(marker), m.FadeIn(tag));
      }),
      say`The frame is twelve and a half milliseconds long, and it ends as three hundred samples of sound.`,
      show`A thin grey bracket under the marked frame spans its 300 samples of the wave.``30%`((s) => {
        const y = strip.bottom - 0.2;
        const brace = m.VGroup(
          m.Line([x0, y], [x1, y]).setStroke(DIM, { width: 3, opacity: 1 }),
          m.Line([x0, y], [x0, y + 0.14]).setStroke(DIM, { width: 3, opacity: 1 }),
          m.Line([x1, y], [x1, y + 0.14]).setStroke(DIM, { width: 3, opacity: 1 }),
        );
        const tag = label(`${H.settings.hop} samples · 12.5 ms`, DIM, 16);
        tag.moveTo([x1 + 0.12 + tag.width / 2, y]);
        s.play(m.Create(brace), m.FadeIn(tag));
      }),

      paragraph`Each frame enters the head as one hundred ninety-five numbers: one hundred ninety-two from the body and the three curves of pitch, voicing and energy.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`The frame enters the head as a column of numbers.`,
      show`Out of the marked frame, a violet column of 192 ticks (the real body values of frame 66) drops to the lower left.``50%`((s) => {
        const col = body(3);
        bodyTag = label(`${H.input.hidden[3]!.length} body values`, TOKEN, 16).moveTo([NEAR_X, -2.5]);
        s.play(m.TransformFromCopy(marker, col), { runTime: 1.5 });
        s.play(m.FadeIn(bodyTag));
        columns[3] = col;
      }),
      say`One hundred ninety-two of them come from the body, the part of the model before the head.`,
      say`Three more give the pitch, the voicing and the energy of the frame.`,
      show`Three short ticks, each from a small dot on its zero line, join under the violet column: amber for pitch, teal for voicing, blue for energy (the real values of frame 66).``35%`((s) => {
        const ticks = cond(3);
        condTags = m.VGroup(
          ...["pitch", "voicing", "energy"].map((text, j) => label(text, condColors[j]!, 16).moveTo([NEAR_X, condY(j)])),
        );
        s.play(m.FadeIn(ticks, { shift: [0, 0.15] }), m.FadeIn(condTags));
        columns[3] = m.VGroup(columns[3]!, ticks);
      }),

      paragraph`The input layer is a convolution over time with a kernel of seven frames: each output frame mixes seven input frames into two hundred fifty-six channels.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`The first layer is a convolution over time, with a kernel of seven frames.`,
      show`Six more columns (the real inputs of frames 63 to 69) appear beside the first, three on each side, under a grey bracket.``40%`((s) => {
        const more: m.Mobject[] = [];
        for (const k of [2, 4, 1, 5, 0, 6]) {
          columns[k] = m.VGroup(body(k), cond(k));
          more.push(columns[k]!);
        }
        const numbers = m.VGroup(
          ...[0, 1, 2, 3, 4, 5, 6].map((k) => label(`${first + k}`, k === 3 ? INK : DIM, 16).moveTo([colX(k), TOP + 0.17])),
        );
        const y = TOP + 0.4;
        const top = m.VGroup(
          bracket(colX(0) - HALF, colX(6) + HALF, y, -0.08),
          label(`kernel · ${H.settings.head_kernel} frames`, DIM, 16).moveTo([CX, y + 0.22]),
        );
        s.play(bodyTag.animate.shift([FAR_X - NEAR_X, 0]), condTags.animate.shift([FAR_X - NEAR_X, 0]));
        s.play(m.LaggedStart(...more.map((c) => m.FadeIn(c)), { lagRatio: 0.3 }), { runTime: 1.5 });
        s.play(m.FadeIn(numbers), m.Create(top));
      }),
      say`Each of its outputs mixes the three frames before, the frame itself and the three frames after.`,
      show`Grey lines run from the seven columns into one point at the right.``50%`((s) => {
        const lines = [0, 1, 2, 3, 4, 5, 6].map((k) =>
          m.Line([colX(k) + HALF, TOP - 0.05], point).setStroke(DIM, { width: 1.5, opacity: 0.7 }).setZIndex(-1),
        );
        const dot = m.Dot(point, { radius: 0.06, color: DIM });
        s.play(m.LaggedStart(...lines.map((l) => m.Create(l)), { lagRatio: 0.15 }), { runTime: 1.5 });
        s.play(m.FadeIn(dot));
      }),
      say`Out come two hundred fifty-six channels for the frame.`,
      show`A white column of 256 ticks (the real output of the input layer for frame 66) grows from that point.``40%`((s) => {
        const out = channelColumn(H.input.embedded, OUT_X, BODY_BOTTOM, TOP, 12, INK, 0.45);
        const link = m.Line(point, [OUT_X - 0.5, point[1]]).setStroke(DIM, { width: 1.5, opacity: 0.7 });
        const tag = label(`${H.input.embedded.length} channels · frame ${FRAME}`, INK, 16).moveTo([OUT_X, BODY_BOTTOM - 0.3]);
        s.play(m.Create(link), { runTime: 0.4 });
        s.play(m.GrowFromPoint(out, point), { runTime: 1.5 });
        s.play(m.FadeIn(tag));
      }),
    ];
  },
});
