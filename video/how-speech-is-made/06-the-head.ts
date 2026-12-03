import { defineChapter, say, show } from "@beff/aula";

import { paragraph } from "./kit.ts";

export default defineChapter({
  heading: "The head",
  metaphor:
    "a machine with an input side and an output side: three curves go in on the left, and the wave comes out on the right, laid down in overlapping pieces.",
  rows: () => [
    paragraph`The head is the part that makes the wave. It gets the state of frame transformer B and the three values, and it gives the wave.`({
      sources: [
        "how-speech-is-made/notes.md",
        "../src/aula_voice/model.py",
        "../docs/model.md",
      ],
    }),
    say`The head is the part that makes the wave.`,
    show`A plain green box with the text "head" appears in the middle of the picture. It is a schematic block, with nothing else on screen.``25%`,
    say`Frame transformer B takes the state of frame transformer A, and the three values.`,
    show`The three curves of main-plain appear on the left, stacked on one time axis: the amber pitch curve, the teal voicing bar and the blue energy curve, each with its one word name.``25%`,
    say`The head gets the state of B, and the three values again.`,
    show`A small grey box "state of B" appears above the head box. Arrows go from it, and from the three curves, into the head box.``25%`,

    paragraph`Inside the head are eight ConvNeXt blocks with two hundred fifty six channels and 3.84 million parameters. For each frame, the head gives a magnitude and a phase for each of 601 frequencies. The magnitude is how strong a frequency is. The phase is where its cycle starts.`({
      sources: [
        "how-speech-is-made/notes.md",
        "../src/aula_voice/model.py",
        "../src/aula_voice/config.py",
        "../docs/model.md",
      ],
    }),
    say`Inside the head are eight blocks, with two hundred fifty six channels.`,
    show`The head box splits into a row of eight thin blocks. The arrows stay.``25%`,
    say`Together they hold three point eight four million parameters.`,
    say`For each frame, the head gives two things for each of six hundred and one frequencies.`,
    show`On the right, a plain sine wave appears, one frequency, in white. The number 601 is written beside it.``25%`,
    say`The first is the magnitude. It says how strong the frequency is.`,
    show`The sine wave grows taller, around its middle line.``25%`,
    say`The second is the phase. It says where the cycle of the frequency starts.`,
    show`The sine wave slides to the side, and keeps its height.``25%`,

    paragraph`An inverse STFT turns the magnitudes and the phases into the wave. Each frame gives a piece of wave four frames long (window 1,200 samples), and each piece starts one frame (hop 300 samples) after the last. The pieces overlap and add up to the wave.`({
      sources: [
        "how-speech-is-made/notes.md",
        "../src/aula_voice/model.py",
        "../src/aula_voice/config.py",
      ],
    }),
    say`An inverse STFT turns these numbers into the wave.`,
    show`The sine wave becomes one short piece of wave, with soft edges, in green.``25%`,
    say`Each frame gives one piece, four frames long. Each piece starts one frame after the last, so the pieces overlap.`,
    show`More pieces of the same length appear in a row, each one a quarter of its length to the right of the one before. They overlap.``25%`,
    say`The pieces add up to the wave.`,
    show`The pieces leave. In their place, the wave of main-plain appears in green, as the outline of its peaks.``25%`,

    paragraph`The model has no noise input, so the head adds no random part. The wave comes only from what goes into the head.`({
      sources: [
        "how-speech-is-made/notes.md",
        "../docs/model.md",
        "../src/aula_voice/model.py",
      ],
    }),
    say`The model has no noise input. So the head adds no random part.`,
    show`A vertical marker moves along the three curves from left to right, and a matching marker moves along the green wave on the right at the same pace.``100%`,
    say`The wave comes only from the curves and the state that go in.`,
  ],
});
