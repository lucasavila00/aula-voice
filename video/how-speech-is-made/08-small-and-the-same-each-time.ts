import { defineChapter, say, show } from "@beff/aula";

import { paragraph } from "./kit.ts";

export default defineChapter({
  heading: "Small and the same each time",
  metaphor:
    "a scale drawing: bars as long as the parts of the model, then the same tokens pressed through one box, with one wave out.",
  rows: () => [
    paragraph`The model has about eight point four million parameters, and the head is the biggest part. The bars show the parts to the same scale.`({
      sources: ["how-speech-is-made/notes.md", "../src/aula_voice/model.py"],
    }),
    say`The model is small. It has about eight point four million parameters.`,
    show`one long grey bar grows from the left edge: the whole model, with the label 8.4M above its right end``25%`,
    say`Here are its parts, to the same scale. The text encoder, the duration predictor, and two frame transformers. Small embedding tables hold the rest.`,
    show`from the long bar, four shorter grey bars grow below it, one row each, in this order: encoder, duration, frame A, frame B. Each starts at the left edge and is as long as its parameter count on the scale of the long bar. Its name is at its left.``25%`,
    say`Then the head. It is the biggest part, with about three point eight million.`,
    show`a fifth bar grows below them, on the same scale, in green: it is longer than any other bar. Its name, head, is at its left.``25%`,

    paragraph`The weights file is 33.5 megabytes at fp32 and about 17 megabytes at fp16. The model runs in a web browser, and aula narrates its videos with it.`({
      sources: [
        "how-speech-is-made/notes.md",
        "../src/aula_voice/export.py",
        "../docs/model.md",
        "../README.md",
      ],
    }),
    say`The weights file is thirty-three and a half megabytes in full precision.`,
    show`the five part bars leave. The long grey bar stays, now as the weights file at fp32: its label changes to 33.5 MB, and its name, fp32, is at its left.``25%`,
    say`In half precision, it is about seventeen megabytes.`,
    show`a second grey bar grows below the first, from the same left edge, about half as long (17 against 33.5). Its name, fp16, is at its left, and its label is 17 MB.``25%`,
    say`The model runs in a web browser, and aula narrates its videos with it.`,

    paragraph`The model has no noise input, so the same tokens and the same values give the same wave. The sample script runs on one thread and writes a hash of each file in a manifest. Two runs give the same files.`({
      sources: [
        "how-speech-is-made/notes.md",
        "../src/aula_voice/model.py",
        "../src/aula_voice/samples.py",
        "../tests/test_samples.py",
      ],
    }),
    say`The model has no noise input.`,
    show`the two file bars shrink into one green box, named model, in the middle of the picture. From the left, the token strip of one sample enters the box by an arrow. From the right of the box, the wave of the same sample comes out. Nothing else enters the box.``25%`,
    say`So the same tokens, and the same values, give the same wave.`,
    show`a copy of the token strip lifts from the first one and goes below it. A second arrow takes the copy into the same box. The wave on the right does not change, and no second wave appears.``25%`,
    say`The sample script runs the model on one thread, and writes each wave as a file.`,
    show`the wave on the right goes into a file box named main-plain.wav, to its right.``25%`,
    say`It also writes a manifest, with a hash of each file.`,
    show`a second arrow goes from the file box to a box named manifest.json. The label SHA-256 is on the arrow.``25%`,
    say`Two runs on the same machine give the same files.`,
  ],
});
