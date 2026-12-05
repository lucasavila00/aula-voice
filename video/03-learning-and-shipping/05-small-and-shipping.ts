import { defineChapter, m, say, show } from "@beff/aula";

import { DIM, INK, PITCH, WAVE, frames, paragraph, sample, tokenStrip, waveShape } from "./kit.ts";

const NAME_SIZE = 26;
const BAR_HEIGHT = 0.42;
const BAR_LEFT = -4.4;
/** The length of the whole model (8,982,287 parameters) in frame units. */
const MODEL_LENGTH = 4.5;
const TOTAL_PARAMS = 8_982_287;
const PER_PARAMETER = MODEL_LENGTH / TOTAL_PARAMS;

function barLength(parameters: number): number {
  return parameters * PER_PARAMETER;
}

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

function value(text: string, length: number, y: number, color: m.Color = INK): m.Mobject {
  return m.Text(text, { fontSize: NAME_SIZE, color }).moveTo([BAR_LEFT + length + 0.25, y]).alignTo([BAR_LEFT + length + 0.25, y], m.LEFT);
}

function labelledBox(text: string, center: m.Point, width: number): m.Mobject {
  const rect = m
    .Rectangle({ width, height: 0.7 })
    .setStroke(DIM, { width: 3, opacity: 1 })
    .setFill(DIM, { opacity: 0.15 })
    .moveTo(center);
  const label = m.Text(text, { fontSize: 20, color: INK }).moveTo(center);
  return m.VGroup(rect, label);
}

function arrow(from: m.Point, to: m.Point): m.Mobject {
  return m.Arrow(from, to, { buff: 0, color: DIM, strokeWidth: 5, tipLength: 0.22 });
}

/** Weight-file bars share one byte scale capped so the largest fits. */
const MAX_BYTES = 35_955_076;
const BYTE_LENGTH = 5.8;

function byteBar(bytes: number, y: number, color: m.Color = DIM): m.Mobject {
  return bar((bytes / MAX_BYTES) * BYTE_LENGTH, y, color);
}

export default defineChapter({
  heading: "Small and shipping",
  metaphor:
    "a scale drawing: bars as long as the parts of the model, then four weight-file bars, then the same tokens through one box to one wave.",
  rows: () => {
    const KOKORO = 82_000_000;
    const parts = [
      { name: "encoder", parameters: 1_588_864 },
      { name: "duration", parameters: 123_777 },
      { name: "frame A", parameters: 795_971 },
      { name: "frame B", parameters: 1_985_984 },
      { name: "head", parameters: 4_452_363 },
    ];
    const kokoroY = 1.9;
    const modelY = 1.1;
    const partY = (index: number) => 0.15 - index * 0.75;

    const kokoroBar = bar(Math.min(barLength(KOKORO), 11.5 + 3), kokoroY);
    const kokoroName = name("Kokoro 82M", kokoroY);
    const modelBar = bar(barLength(TOTAL_PARAMS), modelY);
    const modelName = name("model 9.0M", modelY);

    const partBars = parts.map((part, index) => bar(barLength(part.parameters), partY(index)));
    const partNames = parts.map((part, index) => name(part.name, partY(index)));

    const weights = [
      { name: "f32", bytes: 35_955_076, label: "36.0 MB", y: 1.6 },
      { name: "f16", bytes: 17_990_326, label: "18.0 MB", y: 0.7 },
      { name: "f16+text fp32", bytes: 21_484_448, label: "21.2 MB", y: -0.2, accent: true },
      { name: "f16+prosody", bytes: 23_076_822, label: "23.1 MB", y: -1.1 },
    ] as const;

    const weightBars = weights.map((w) => byteBar(w.bytes, w.y, "accent" in w && w.accent ? PITCH : DIM));
    const weightNames = weights.map((w) => name(w.name, w.y));
    const weightValues = weights.map((w, i) =>
      value(w.label, (w.bytes / MAX_BYTES) * BYTE_LENGTH, w.y, "accent" in w && w.accent ? PITCH : INK),
    );
    const aulaUses = m.Text("aula uses this file", { fontSize: 24, color: PITCH }).moveTo([0, -1.9]);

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
      paragraph`The model has 8,982,287 parameters, against 82 million for Kokoro, and the head is the biggest part at 4,452,363. The bars show the parts to the same scale.`({
        sources: ["03-learning-and-shipping/notes.md", "../docs/arch/run-6-arm-23.md", "../src/aula_voice/model.py"],
      }),
      say`Kokoro, the larger model, has eighty-two million parameters. This model is small: about nine million.`,
      show`two grey bars grow from the left edge, on one scale: first Kokoro, 82 million parameters, about nine times the model, drawn to scale: it runs past the whole model and off the right edge of the frame, with no end and no gap; below it the whole model, 8,982,287 parameters. Each has its name and value at its left: Kokoro 82M, model 9.0M.``100%`((s) => {
        s.play(m.GrowFromEdge(kokoroBar, m.LEFT), m.FadeIn(kokoroName), { runTime: 3.1 });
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
      say`Then the head. It has about four point five million, the biggest of these parts.`,
      show`a fifth part bar grows below them, on the same scale, in grey like the other part bars: 4,452,363 parameters, longer than any other part bar. Its name, head, is at its left.``100%`((s) => {
        s.play(m.GrowFromEdge(partBars[4]!, m.LEFT), m.FadeIn(partNames[4]!), { runTime: 2.5 });
      }),
      say`Small tables hold the rest.`,

      paragraph`Release v0.2.0 ships four weight files. All-f16 had 2 of 22 texts with other durations (SNR median 12.0 dB); f16 with the text side in f32 at 21.2 MB had 0 duration diffs (SNR 9.3 dB); text and prosody in f32 had SNR 66.2 dB. The owner picked text-side f32 because its durations match f32 and the ear treated the quants as equal. aula uses that file (21,484,448 bytes). The model runs in a web browser, and aula 0.8.0 narrates with aula-voice v0.2.0.`({
        sources: [
          "03-learning-and-shipping/notes.md",
          "../docs/arch/run-6-arm-23.md",
          "../docs/adr/001-run-6-narrator-head.md",
          "../docs/model.md",
        ],
      }),
      say`The release holds four weight files.`,
      show`Kokoro and the five part bars leave, and the model bar leaves with them. Four grey bars grow, one under another, on a shared byte scale: f32 at about thirty-six megabytes, all f16 at about eighteen, f16 with the text side in fp32 at twenty-one point two, and f16 with text and prosody in fp32 at about twenty-three. Their names are at the left and their sizes at the right. The aula file is amber.``100%`((s) => {
        s.play(m.FadeOut(kokoroBar, kokoroName, modelBar, modelName, ...partBars, ...partNames));
        for (let i = 0; i < weightBars.length; i++) {
          s.play(m.GrowFromEdge(weightBars[i]!, m.LEFT), m.FadeIn(weightNames[i]!, weightValues[i]!), { runTime: 1.2 });
        }
      }),
      say`All f16 moved two of twenty-two texts by one frame, at a median SNR of twelve point oh decibels.`,
      say`With the text side in f32, at twenty-one point two megabytes, no text changed its durations, at a median SNR of nine point three decibels.`,
      say`With text and prosody in f32, the median SNR is sixty-six point two decibels.`,
      say`The owner picked the text-side file in f32 because its durations match f32, and the owner's ear treated the quants as equal.`,
      show`The note aula uses this file fades in under the amber bar. Texts on screen: 8.``40%`((s) => {
        s.play(m.FadeIn(aulaUses));
      }),
      say`aula uses that file: about twenty-one point two megabytes.`,
      say`That model runs in a web browser, and aula narrates its videos with this release.`,

      paragraph`The head adds no random part, and the rest of the model does not either, so the same tokens give the same wave. The sample script runs on one thread and writes a hash of each file in a manifest. Two runs on the same machine give the same files.`({
        sources: [
          "03-learning-and-shipping/notes.md",
          "../docs/arch/run-6-arm-23.md",
          "../src/aula_voice/model.py",
          "../src/aula_voice/samples.py",
          "../tests/test_samples.py",
        ],
      }),
      say`Now the whole model is one box. Its head adds no random part, and the rest does not either.`,
      show`the four weight bars and their labels leave. A grey box named model grows in the middle of the picture.``100%`((s) => {
        s.play(m.FadeOut(...weightBars, ...weightNames, ...weightValues, aulaUses));
        s.play(m.FadeIn(modelBox, boxName));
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
