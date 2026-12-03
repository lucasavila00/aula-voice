import { defineChapter, say, show } from "@beff/aula";

import { paragraph } from "./kit.ts";

export default defineChapter({
  heading: "Small and the same each time",
  metaphor:
    "a scale drawing: bars as long as the parts of the model. Then the bars leave, the whole model is one grey box, and the same tokens go through it to one wave. Two short ideas, one after the other.",
  rows: () => [
    paragraph`The model has 8,366,006 parameters, against 82 million for Kokoro, and the head is the biggest part. The bars show the parts to the same scale.`({
      sources: ["how-speech-is-made/notes.md", "../src/aula_voice/model.py", "../README.md"],
    }),
    say`Kokoro, the larger model, has eighty-two million parameters. This model is small: about eight point four million.`,
    show`one long grey bar grows from the left edge: the whole model, 8,366,006 parameters, with the label 8.4M above its right end``25%`,
    say`The text encoder reads the tokens. It has about one point six million.`,
    show`below the long bar, a grey bar grows from the left edge, on the scale of the long bar: 1,588,864 parameters. Its name, encoder, is at its left.``25%`,
    say`The duration predictor has about one hundred twenty thousand.`,
    show`a second part bar grows below it, on the same scale: 123,777 parameters, a very short bar. Its name, duration, is at its left.``25%`,
    say`Two frame transformers work on the frames: about eight hundred thousand, and about two million.`,
    show`two more grey part bars grow below, one row each, on the same scale: frame A with the prosody layers, 795,971 parameters, then frame B, 1,985,984. Their names, frame A and frame B, are at their left.``25%`,
    say`Then the head. It has about three point eight million, the biggest of these parts.`,
    show`a fifth part bar grows below them, on the same scale, in grey like the other part bars: 3,836,082 parameters, longer than any other part bar. Its name, head, is at its left.``25%`,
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
    show`the five part bars leave. The long grey bar stays, now as the weights in fp32: its label changes to 33.5 MB, and its name, fp32, is at its left. The few small tables, 35,328 parameters, are not drawn.``25%`,
    say`In fp16, each number takes two bytes. The file that aula ships is about seventeen megabytes.`,
    show`a second grey bar grows below the first, from the same left edge, about half as long (17 against 33.5). Its name, fp16, is at its left, and its label is 17 MB.``25%`,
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
    show`the fp16 bar leaves. The long fp32 bar turns into a grey box named model, in the middle of the picture, and its label leaves with it.``25%`,
    say`Give it the tokens of a sentence.`,
    show`the token strip of the sample main-plain, as the kit draws it from curves.json, slides in from the left edge of the picture. An arrow takes it into the box.``25%`,
    say`It finds the durations and curves from them.`,
    show`from the right of the box, the real wave of the same sample main-plain grows out, as the kit draws it from curves.json.``25%`,
    say`So the same tokens give the same wave.`,
    show`a copy of the token strip lifts from the first one and goes in a second row below it. A second arrow takes the copy into the same box. In its own row under the first wave, a second wave grows out of the box, on the same scale and aligned with the first. It is the same main-plain data drawn a second time, to show the idea: the data has one run.``25%`,
    say`The script runs on one thread, and writes each wave as a file.`,
    show`the first wave goes into a file box named main-plain.wav, to its right.``25%`,
    say`It writes a manifest with the hash of each file. A hash is a short code of a file.`,
    show`a second arrow goes from the file box to a box named manifest.json. The label SHA-256 is on the arrow.``25%`,
    say`Two runs on the same machine, with the same checkpoint, give the same files and hashes.`,
  ],
});
