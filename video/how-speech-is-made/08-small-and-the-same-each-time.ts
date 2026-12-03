import { defineChapter, pronounce, say, show } from "@beff/aula";

import { paragraph } from "./kit.ts";

export default defineChapter({
  heading: "Small and the same each time",
  metaphor:
    "a scale drawing: bars as long as the parts of the model. Then the bars leave, the whole model is one grey box, and the same tokens go through it to one wave. Two short ideas, one after the other.",
  rows: () => [
    paragraph`The model has 8,366,006 parameters, and the head is the biggest part. The bars show the parts to the same scale.`({
      sources: ["how-speech-is-made/notes.md", "../src/aula_voice/model.py"],
    }),
    say`The model is small. It has about eight point four million parameters.`,
    show`one long grey bar grows from the left edge: the whole model, 8,366,006 parameters, with the label 8.4M above its right end``25%`,
    say`Here are its parts. The text encoder has about one point six million.`,
    show`below the long bar, a grey bar grows from the left edge, on the scale of the long bar: 1,588,864 parameters. Its name, encoder, is at its left.``25%`,
    say`The duration predictor has about one hundred twenty thousand.`,
    show`a second part bar grows below it, on the same scale: 123,777 parameters, a very short bar. Its name, duration, is at its left.``25%`,
    say`The two frame transformers have about eight hundred thousand, and about two million.`,
    show`two more grey part bars grow below, one row each, on the same scale: frame A with the prosody layers, 795,971 parameters, then frame B, 1,985,984. Their names, frame A and frame B, are at their left.``25%`,
    say`Then the head. It has about three point eight million, the biggest of these parts.`,
    show`a fifth part bar grows below them, on the same scale, in green: 3,836,082 parameters, longer than any other part bar. Its name, head, is at its left.``25%`,
    say`A few small tables hold the rest.`,

    paragraph`The weights file is 33.5 megabytes at fp32 and about 17 megabytes at fp16. The model runs in a web browser, and aula narrates its videos with it.`({
      sources: [
        "how-speech-is-made/notes.md",
        "../src/aula_voice/export.py",
        "../docs/model.md",
        "../README.md",
      ],
    }),
    say`In full precision, called ${pronounce("fp32", { say: "F P thirty-two" })}, each number takes four bytes. The weights file is thirty-three and a half megabytes.`,
    show`the five part bars leave. The long grey bar stays, now as the weights file: its label changes to 33.5 MB, and its name, fp32, is at its left. The few small tables, 35,328 parameters, are not drawn.``25%`,
    say`In half precision, called ${pronounce("fp16", { say: "F P sixteen" })}, each number takes two bytes. The file is about seventeen megabytes.`,
    show`a second grey bar grows below the first, from the same left edge, about half as long (17 against 33.5). Its name, fp16, is at its left, and its label is 17 MB.``25%`,
    say`The model runs in a web browser, and aula narrates its videos with it.`,

    paragraph`The model has no noise input, so the same tokens give the same wave. The sample script runs on one thread and writes a hash of each file in a manifest. Two runs on the same machine give the same files.`({
      sources: [
        "how-speech-is-made/notes.md",
        "../src/aula_voice/model.py",
        "../src/aula_voice/samples.py",
        "../tests/test_samples.py",
      ],
    }),
    say`Now the whole model is one box.`,
    show`the fp16 bar leaves. The long fp32 bar turns into a grey box named model, in the middle of the picture, and its label leaves with it.``25%`,
    say`Give it the tokens of a sentence.`,
    show`the token strip of the sample main-plain, as the kit draws it from curves.json, slides in from the left edge of the picture. An arrow takes it into the box.``25%`,
    say`The model has no noise input: it is given no random numbers. It finds the durations and the curves from the tokens.`,
    show`from the right of the box, the real wave of the same sample main-plain grows out, as the kit draws it from curves.json.``25%`,
    say`So the same tokens give the same wave.`,
    show`a copy of the token strip lifts from the first one and goes below it. A second arrow takes the copy into the same box. A second wave comes out of the box and is drawn exactly over the first, which does not change. It is the same real wave drawn again, to show the idea: the data has one run.``25%`,
    say`The sample script runs the model on one thread, and writes each wave as a file.`,
    show`the wave on the right goes into a file box named main-plain.wav, to its right.``25%`,
    say`It also writes a manifest, with a hash of each file.`,
    show`a second arrow goes from the file box to a box named manifest.json. The label SHA-256 is on the arrow.``25%`,
    say`Two runs on the same machine, with the same checkpoint, give the same files.`,
  ],
});
