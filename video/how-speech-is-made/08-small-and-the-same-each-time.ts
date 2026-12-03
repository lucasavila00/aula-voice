import { defineChapter, m, say, show } from "@beff/aula";

import { DIM, INK, WAVE, frames, paragraph, sample, tokenStrip, waveShape } from "./kit.ts";

const NAME_SIZE = 26;
const BAR_HEIGHT = 0.42;
const BAR_LEFT = -4.4;
/** The length of the whole model (8,366,006 parameters) in frame units: every bar below is on this scale. */
const MODEL_LENGTH = 6;
const PER_PARAMETER = MODEL_LENGTH / 8_366_006;

function barLength(parameters: number): number {
  return parameters * PER_PARAMETER;
}

/** A grey bar that starts at `BAR_LEFT` and is `length` long, at height `y`. */
function bar(length: number, y: number): m.Mobject {
  return m
    .Rectangle({ width: length, height: BAR_HEIGHT })
    .setStroke(DIM, { width: 0 })
    .setFill(DIM, { opacity: 0.85 })
    .moveTo([BAR_LEFT + length / 2, y]);
}

/** The name of a bar, to its left and right-aligned on it. */
function name(text: string, y: number): m.Mobject {
  return m.Text(text, { fontSize: NAME_SIZE, color: INK }).moveTo([BAR_LEFT - 0.25, y]).alignTo([BAR_LEFT - 0.25, y], m.RIGHT);
}

/** A text at the right end of a bar. */
function value(text: string, length: number, y: number): m.Mobject {
  return m.Text(text, { fontSize: NAME_SIZE, color: INK }).moveTo([BAR_LEFT + length + 0.25, y]).alignTo([BAR_LEFT + length + 0.25, y], m.LEFT);
}

/** A box with a text inside it: a file, or a manifest. */
function labelledBox(text: string, center: m.Point, width: number): m.Mobject {
  const rect = m
    .Rectangle({ width, height: 0.7 })
    .setStroke(DIM, { width: 3, opacity: 1 })
    .setFill(DIM, { opacity: 0.15 })
    .moveTo(center);
  const label = m.Text(text, { fontSize: 22, color: INK }).moveTo(center);
  return m.VGroup(rect, label);
}

function arrow(from: m.Point, to: m.Point): m.Mobject {
  return m.Arrow(from, to, { buff: 0, color: DIM, strokeWidth: 5, tipLength: 0.22 });
}

export default defineChapter({
  heading: "Small and the same each time",
  metaphor:
    "a scale drawing: bars as long as the parts of the model. Then the bars leave, the whole model is one grey box, and the same tokens go through it to one wave. Two short ideas, one after the other.",
  rows: () => {
    // The sizes: parameters, from `parameter_counts` of model.py. The bars are drawn to scale.
    const KOKORO = 82_000_000;
    const parts = [
      { name: "encoder", parameters: 1_588_864 },
      { name: "duration", parameters: 123_777 },
      { name: "frame A", parameters: 795_971 },
      { name: "frame B", parameters: 1_985_984 },
      { name: "head", parameters: 3_836_082 },
    ];
    const kokoroY = 1.9;
    const modelY = 1.1;
    const partY = (index: number) => 0.15 - index * 0.75;

    // The Kokoro bar is 10 times the model bar (82M against 8.4M), too long for the frame: it is drawn cut after
    // the end of the model bar. The gap and its two slashes say that the bar goes on, then it ends inside the frame.
    const kokoroGap = [2.0, 2.8] as const;
    const kokoroEnd = 6.5;
    const kokoroNear = m.Rectangle({ width: kokoroGap[0] - BAR_LEFT, height: BAR_HEIGHT }).setStroke(DIM, { width: 0 }).setFill(DIM, { opacity: 0.85 }).moveTo([(BAR_LEFT + kokoroGap[0]) / 2, kokoroY]);
    const kokoroFar = m.Rectangle({ width: kokoroEnd - kokoroGap[1], height: BAR_HEIGHT }).setStroke(DIM, { width: 0 }).setFill(DIM, { opacity: 0.85 }).moveTo([(kokoroGap[1] + kokoroEnd) / 2, kokoroY]);
    const breakMarks = m.VGroup(
      ...kokoroGap.map((x) => m.Line([x - 0.12, kokoroY - 0.4], [x + 0.12, kokoroY + 0.4]).setStroke(INK, { width: 4, opacity: 1 })),
    );
    const kokoroName = name("Kokoro 82M", kokoroY);
    const modelBar = bar(barLength(8_366_006), modelY);
    const modelName = name("model 8.4M", modelY);

    const partBars = parts.map((part, index) => bar(barLength(part.parameters), partY(index)));
    const partNames = parts.map((part, index) => name(part.name, partY(index)));

    // The weights file: the model bar stays, as fp32, and fp16 is about half as long.
    const weightsY = 0.4;
    const fp32Name = name("fp32", weightsY);
    const fp32Value = value("33.5 MB", barLength(8_366_006), weightsY);
    const fp16Length = barLength(8_366_006) * (17 / 33.5);
    const fp16Y = -0.5;
    const fp16Bar = bar(fp16Length, fp16Y);
    const fp16Name = name("fp16", fp16Y);
    const fp16Value = value("17 MB", fp16Length, fp16Y);

    // The model as one box, between the tokens and the wave.
    const plain = sample("main-plain");
    const total = frames(plain);
    const rowTop = 0.5;
    const rowBottom = -1.5;
    const middle = (rowTop + rowBottom) / 2;
    const stripBox = (y: number) => ({ left: -6.9, right: -4.7, bottom: y - 0.22, top: y + 0.22 });
    const waveBox = (y: number) => ({ left: -1.9, right: 0.3, bottom: y - 0.5, top: y + 0.5 });
    const modelBox = m
      .Rectangle({ width: 1.4, height: 3.8 })
      .setStroke(DIM, { width: 3, opacity: 1 })
      .setFill(DIM, { opacity: 0.15 })
      .moveTo([-3.3, middle]);
    const boxName = m.Text("model", { fontSize: NAME_SIZE, color: INK }).moveTo([-3.3, middle]);

    const strip1 = tokenStrip(plain.tokens, stripBox(rowTop), total, { symbols: false });
    const strip2 = tokenStrip(plain.tokens, stripBox(rowBottom), total, { symbols: false });
    const wave1 = waveShape(plain.peak, waveBox(rowTop), total, WAVE);
    const wave2 = waveShape(plain.peak, waveBox(rowBottom), total, WAVE);
    const in1 = arrow([-4.6, rowTop], [-4.05, rowTop]);
    const in2 = arrow([-4.6, rowBottom], [-4.05, rowBottom]);
    const out1 = arrow([-2.55, rowTop], [-2.0, rowTop]);
    const out2 = arrow([-2.55, rowBottom], [-2.0, rowBottom]);

    const toFile1 = arrow([0.4, rowTop], [0.9, rowTop]);
    const toFile2 = arrow([0.4, rowBottom], [0.9, rowBottom]);
    const file1 = labelledBox("main-plain.wav", [2.15, rowTop], 2.4);
    const file2 = labelledBox("main-plain.wav", [2.15, rowBottom], 2.4);
    const toManifest1 = arrow([3.4, rowTop], [4.5, rowTop]);
    const toManifest2 = arrow([3.4, rowBottom], [4.5, rowBottom]);
    const hashName = m.Text("SHA-256", { fontSize: 18, color: INK }).moveTo([3.95, rowTop + 0.3]);
    const manifest1 = labelledBox("manifest.json", [5.7, rowTop], 2.3);
    const manifest2 = labelledBox("manifest.json", [5.7, rowBottom], 2.3);
    const equals = m.Text("=", { fontSize: 44, color: INK }).moveTo([5.7, middle]);

    return [
      paragraph`The model has 8,366,006 parameters, against 82 million for Kokoro, and the head is the biggest part. The bars show the parts to the same scale.`({
        sources: ["how-speech-is-made/notes.md", "../src/aula_voice/model.py", "../README.md"],
      }),
      say`Kokoro, the larger model, has eighty-two million parameters. This model is small: about eight point four million.`,
      show`two grey bars grow from the left edge, on one scale: first Kokoro, 82 million parameters, ten times the model, drawn cut after the end of the model bar: it runs past the whole model, then a gap with two slashes across it, then the bar goes on and ends with a square end inside the frame; below it the whole model, 8,366,006 parameters. Each has its name and value at its left: Kokoro 82M, model 8.4M.``100%`((s) => {
        s.play(m.GrowFromEdge(kokoroNear, m.LEFT), m.FadeIn(kokoroName), { runTime: 1.5 });
        s.play(m.GrowFromEdge(kokoroFar, m.LEFT), { runTime: 0.8 });
        s.play(m.FadeIn(breakMarks), { runTime: 0.8 });
        s.play(m.GrowFromEdge(modelBar, m.LEFT), m.FadeIn(modelName), { runTime: 1.8 });
      }),
      say`The text encoder reads the tokens. It has about one point six million.`,
      show`below the model bar, a grey bar grows from the left edge, on the scale of the model bar: 1,588,864 parameters. Its name, encoder, is at its left.``100%`((s) => {
        s.play(m.GrowFromEdge(partBars[0]!, m.LEFT), m.FadeIn(partNames[0]!), { runTime: 2.5 });
      }),
      say`The duration predictor has about one hundred twenty thousand.`,
      show`a second part bar grows below it, on the same scale: 123,777 parameters, a very short bar. Its name, duration, is at its left.``100%`((s) => {
        s.play(m.GrowFromEdge(partBars[1]!, m.LEFT), m.FadeIn(partNames[1]!), { runTime: 2 });
      }),
      say`Two frame transformers work on the frames: about eight hundred thousand, and about two million.`,
      show`two more grey part bars grow below, one row each, on the same scale: frame A with the prosody layers, 795,971 parameters, then frame B, 1,985,984. Their names, frame A and frame B, are at their left.``100%`((s) => {
        s.play(m.GrowFromEdge(partBars[2]!, m.LEFT), m.FadeIn(partNames[2]!), { runTime: 1.5 });
        s.play(m.GrowFromEdge(partBars[3]!, m.LEFT), m.FadeIn(partNames[3]!), { runTime: 1.5 });
      }),
      say`Then the head. It has about three point eight million, the biggest of these parts.`,
      show`a fifth part bar grows below them, on the same scale, in grey like the other part bars: 3,836,082 parameters, longer than any other part bar. Its name, head, is at its left.``100%`((s) => {
        s.play(m.GrowFromEdge(partBars[4]!, m.LEFT), m.FadeIn(partNames[4]!), { runTime: 2.5 });
      }),
      say`Small tables hold the rest.`,

      paragraph`The weights are 33.5 megabytes at fp32 and the ONNX file that aula ships is about 17 megabytes at fp16. The model runs in a web browser, and aula narrates its videos with it.`({
        sources: [
          "how-speech-is-made/notes.md",
          "../src/aula_voice/export.py",
          "../docs/model.md",
          "../README.md",
        ],
      }),
      say`In fp32, each number takes four bytes. The weights come to thirty-three and a half megabytes.`,
      show`Kokoro and the five part bars leave. The model bar moves down a little and stays, now as the weights in fp32: its name changes to fp32, and its label is 33.5 MB at its right end. The few small tables, 35,328 parameters, are not drawn.``100%`((s) => {
        s.play(
          m.FadeOut(kokoroNear, kokoroFar, breakMarks, kokoroName, modelName, ...partBars, ...partNames),
          modelBar.animate.shift([0, weightsY - modelY]),
          m.FadeIn(fp32Name),
        );
        s.play(m.FadeIn(fp32Value));
      }),
      say`In fp16, each number takes two bytes. The file that aula ships is about seventeen megabytes.`,
      show`a second grey bar grows below the first, from the same left edge, about half as long (17 against 33.5). Its name, fp16, is at its left, and its label is 17 MB.``100%`((s) => {
        s.play(m.GrowFromEdge(fp16Bar, m.LEFT), m.FadeIn(fp16Name), { runTime: 2.5 });
        s.play(m.FadeIn(fp16Value));
      }),
      say`That file runs in a web browser, and aula narrates its videos with it.`,

      paragraph`The head adds no random part, and the rest of the model does not either, so the same tokens give the same wave. The sample script runs on one thread and writes a hash of each file in a manifest. Two runs on the same machine give the same files.`({
        sources: [
          "how-speech-is-made/notes.md",
          "../src/aula_voice/model.py",
          "../src/aula_voice/samples.py",
          "../tests/test_samples.py",
        ],
      }),
      say`Now the whole model is one box. Its head adds no random part, and the rest does not either.`,
      show`the fp16 bar leaves. The long fp32 bar turns into a grey box named model, in the middle of the picture, and its label leaves with it.``100%`((s) => {
        s.play(m.FadeOut(fp16Bar, fp16Name, fp16Value, fp32Value));
        s.play(m.Transform(modelBar, modelBox), m.FadeOut(fp32Name), m.FadeIn(boxName));
      }),
      say`Give it the tokens of a sentence.`,
      show`the token strip of the sample main-plain, as the kit draws it from curves.json, slides in from the left edge of the picture. An arrow takes it into the box.``100%`((s) => {
        s.play(m.FadeIn(strip1, { shift: [-1.5, 0] }));
        s.play(m.GrowArrow(in1));
      }),
      say`It finds the durations and curves from them.`,
      show`from the right of the box, the real wave of the same sample main-plain grows out, as the kit draws it from curves.json.``100%`((s) => {
        s.play(m.GrowArrow(out1));
        s.play(m.GrowFromEdge(wave1, m.LEFT));
      }),
      say`So the same tokens give the same wave.`,
      show`a copy of the token strip lifts from the first one and goes in a second row below it. A second arrow takes the copy into the same box. In its own row under the first wave, a second wave grows out of the box, on the same scale and aligned with the first. It is the same main-plain data drawn a second time, to show the idea: the data has one run.``100%`((s) => {
        s.play(m.TransformFromCopy(strip1, strip2));
        s.play(m.GrowArrow(in2));
        s.play(m.GrowArrow(out2), m.GrowFromEdge(wave2, m.LEFT));
      }),
      say`The script runs on one thread, and writes each wave as a file.`,
      show`the first wave goes into a file box named main-plain.wav, to its right.``100%`((s) => {
        s.play(m.GrowArrow(toFile1), m.FadeIn(file1), { runTime: 2 });
      }),
      say`It writes a manifest with the hash of each file. A hash is a short code of a file. A different file gives a different code.`,
      show`a second arrow goes from the file box to a box named manifest.json. The label SHA-256 is on the arrow.``100%`((s) => {
        s.play(m.GrowArrow(toManifest1), m.FadeIn(hashName), { runTime: 2.5 });
        s.play(m.FadeIn(manifest1));
      }),
      say`Two runs on the same machine, with the same checkpoint and PyTorch, give the same wave and the same hash.`,
      show`the same chain is drawn again in the second row, from the second wave: a file box main-plain.wav, an arrow, a box manifest.json. An equals sign appears between the two manifest boxes. No hash value is drawn.``100%`((s) => {
        s.play(m.GrowArrow(toFile2), m.FadeIn(file2));
        s.play(m.GrowArrow(toManifest2), m.FadeIn(manifest2));
        s.play(m.FadeIn(equals));
      }),
    ];
  },
});
