import { defineChapter, m, say, show } from "@beff/aula";

import { DIM, INK, PITCH, WAVE, frames, paragraph, sample, tokenStrip, waveShape } from "./kit.ts";

const NAME_SIZE = 26;
const BAR_HEIGHT = 0.5;
const BAR_LEFT = -4.4;
/** Right edge of the longest bar (inside the frame). Both bars share one scale from BAR_LEFT. */
const BAR_RIGHT = 6.4;
const TOTAL_PARAMS = 8_982_287;
const KOKORO_PARAMS = 82_000_000;

function bar(length: number, y: number, color: m.Color = DIM): m.Mobject {
  return m
    .Rectangle({ width: length, height: BAR_HEIGHT })
    .setStroke(color, { width: 0 })
    .setFill(color, { opacity: 0.85 })
    .moveTo([BAR_LEFT + length / 2, y]);
}

function name(text: string, y: number): m.Mobject {
  return m.Text(text, { fontSize: NAME_SIZE, color: INK }).moveTo([BAR_LEFT - 0.25, y]).alignTo([BAR_LEFT - 0.25, y], m.RIGHT);
}

function arrow(from: m.Point, to: m.Point): m.Mobject {
  return m.Arrow(from, to, { buff: 0, color: DIM, strokeWidth: 5, tipLength: 0.22 });
}

export default defineChapter({
  heading: "Small and shipping",
  metaphor: "a size comparison, one shipped file, then the same tokens through one box to one wave.",
  camera: "off",
  rows: () => {
    const kokoroY = 1.4;
    const modelY = 0.3;
    const fileY = -0.6;

    // One scale: Kokoro fills BAR_LEFT→BAR_RIGHT; the student is TOTAL/KOKORO of that (~1/9).
    const kokoroLength = BAR_RIGHT - BAR_LEFT;
    const modelLength = kokoroLength * (TOTAL_PARAMS / KOKORO_PARAMS);
    const kokoroBar = bar(kokoroLength, kokoroY);
    const kokoroName = name("Kokoro 82M", kokoroY);
    const modelBar = bar(modelLength, modelY, PITCH);
    const modelName = name("model ~9M", modelY);

    const fileBox = m
      .Rectangle({ width: 5.2, height: 0.9 })
      .setStroke(PITCH, { width: 3, opacity: 1 })
      .setFill(PITCH, { opacity: 0.2 })
      .moveTo([0, fileY]);
    const fileLabel = m.Text("21.2 MB · aula uses this file", { fontSize: 24, color: INK }).moveTo([0, fileY]);
    let fileTips: m.Mobject = m.VGroup();

    const plain = sample("main-plain");
    const total = frames(plain);
    const rowTop = 0.6;
    const rowBottom = -1.4;
    const middle = (rowTop + rowBottom) / 2;
    const stripBox = (y: number) => ({ left: -5.8, right: -3.6, bottom: y - 0.22, top: y + 0.22 });
    const waveBox = (y: number) => ({ left: 0.6, right: 3.8, bottom: y - 0.5, top: y + 0.5 });
    const modelBox = m
      .Rectangle({ width: 1.6, height: 2.8 })
      .setStroke(DIM, { width: 3, opacity: 1 })
      .setFill(DIM, { opacity: 0.15 })
      .moveTo([-1.5, middle]);
    const boxName = m.Text("model", { fontSize: NAME_SIZE, color: INK }).moveTo([-1.5, middle]);

    const strip1 = tokenStrip(plain.tokens, stripBox(rowTop), total, { symbols: false });
    const strip2 = tokenStrip(plain.tokens, stripBox(rowBottom), total, { symbols: false });
    const wave1 = waveShape(plain.peak, waveBox(rowTop), total, WAVE);
    const wave2 = waveShape(plain.peak, waveBox(rowBottom), total, WAVE);
    const in1 = arrow([-3.5, rowTop], [-2.4, rowTop]);
    const in2 = arrow([-3.5, rowBottom], [-2.4, rowBottom]);
    const out1 = arrow([-0.6, rowTop], [0.5, rowTop]);
    const out2 = arrow([-0.6, rowBottom], [0.5, rowBottom]);

    return [
      paragraph`The student is about nine million parameters against Kokoro's eighty-two million. aula ships a twenty-one point two megabyte file that stores most weights in half precision but keeps the text and duration side in full precision: on twenty-two check sentences, a file with every weight in half precision changed a token length on two sentences, and this mix changed none — so word timing stays exact.`({
        sources: ["04-learning-and-shipping/notes.md", "../docs/arch/run-6-arm-23.md", "../docs/model.md"],
      }),
      say`Kokoro has about eighty-two million parameters. This model is about nine million.`,
      show`Two bars grow on one scale: Kokoro eighty-two million, running long; below it the model at about nine million, in amber.``100%`((s) => {
        s.play(m.GrowFromEdge(kokoroBar, m.LEFT), m.FadeIn(kokoroName), { runTime: 2.5 });
        s.play(m.GrowFromEdge(modelBar, m.LEFT), m.FadeIn(modelName), { runTime: 1.5 });
      }),
      say`aula ships a twenty-one point two megabyte file: most weights in half precision, the text and duration side in full precision.`,
      show`The size bars leave. A single amber file chip fades in: 21.2 MB, aula uses this file.``50%`((s) => {
        s.play(m.FadeOut(kokoroBar, kokoroName, modelBar, modelName));
        s.play(m.FadeIn(fileBox, fileLabel));
      }),
      say`On twenty-two check sentences, a file with every weight in half precision changed a token length on two sentences. This mix changed none — so word timing stays exact.`,
      show`Under the file chip, a note: 0 of 22 duration diffs · text side full precision.``40%`((s) => {
        const tip = m.Text("0 of 22 duration diffs · text side full precision", { fontSize: 20, color: "#808C98" }).moveTo([
          0,
          fileY - 1.0,
        ]);
        fileTips = m.VGroup(tip);
        s.play(m.FadeIn(tip));
      }),
      say`The model runs in a web browser. aula narrates with it.`,
      show`A second note: browser · aula narrates with it.``30%`((s) => {
        const tip = m.Text("browser · aula narrates with it", { fontSize: 20, color: "#808C98" }).moveTo([0, fileY - 1.55]);
        fileTips = m.VGroup(fileTips, tip);
        s.play(m.FadeIn(tip));
      }),

      paragraph`The model adds no random part, so the same tokens give the same wave.`({
        sources: [
          "04-learning-and-shipping/notes.md",
          "../src/aula_voice/model.py",
          "../tests/test_samples.py",
        ],
      }),
      say`The model adds no random part.`,
      show`The file chip leaves. A grey box named model grows in the middle.``50%`((s) => {
        s.play(m.FadeOut(fileBox, fileLabel, fileTips));
        s.play(m.FadeIn(modelBox, boxName));
      }),
      say`Give it the tokens of a sentence, and it makes a wave.`,
      show`The token strip of main-plain slides in from the left. An arrow takes it into the box, and the wave of the same sample grows out to the right.``100%`((s) => {
        s.play(m.FadeIn(strip1, { shift: [-1.2, 0] }));
        s.play(m.GrowArrow(in1));
        s.play(m.GrowArrow(out1), m.GrowFromEdge(wave1, m.LEFT));
      }),
      say`The same tokens give the same wave — no sampling, no noise input.`,
      show`A copy of the strip settles in a second row. A second wave grows out under the first, the same shape.``100%`((s) => {
        s.play(m.TransformFromCopy(strip1, strip2));
        s.play(m.GrowArrow(in2));
        s.play(m.GrowArrow(out2), m.GrowFromEdge(wave2, m.LEFT));
      }),
    ];
  },
});
