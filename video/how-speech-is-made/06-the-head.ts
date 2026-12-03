import { defineChapter, say, show } from "@beff/aula";

import { paragraph } from "./kit.ts";

export default defineChapter({
  heading: "The head",
  metaphor:
    "a roof laid with overlapping tiles: three curves and a state go in on the left, and each frame lays one tile on the right. The tiles overlap, and together they make the wave.",
  rows: () => [
    paragraph`The head takes the state of frame transformer B and the three values, and it gives the wave.`({
      sources: [
        "how-speech-is-made/notes.md",
        "../src/aula_voice/model.py",
        "../docs/model.md",
      ],
    }),
    say`The head is the part that makes the wave.`,
    show`A plain grey box with the text "head" appears in the middle of the picture. It is a schematic block, with nothing else on screen.``25%`,
    say`It gets the state of frame transformer B.`,
    show`A small grey block "state of B" appears above the head box, and an arrow goes from it down into the head box.``25%`,
    say`It also gets the three values.`,
    show`The three curves of main-plain appear on the left, stacked on one time axis: the amber pitch curve, the teal voicing bar and the blue energy curve, each with its one word name. An arrow goes from each into the head box.``25%`,

    paragraph`For each frame, the head gives a magnitude and a phase for each of 601 frequencies.`({
      sources: [
        "how-speech-is-made/notes.md",
        "../src/aula_voice/model.py",
        "../src/aula_voice/config.py",
        "../docs/model.md",
      ],
    }),
    say`Inside, the head has eight blocks.`,
    show`The head box splits into a row of eight thin blocks. The arrows stay.``25%`,
    say`It holds about three point eight million parameters.`,
    say`For each frame, it gives two numbers for each of six hundred and one frequencies. Here is one frequency, as a schematic sine wave.`,
    show`On the right, a thin dashed grey sine wave appears, one frequency, a schematic drawing and not data. The number 601 is written beside it.``25%`,
    say`The first number is the magnitude. It says how strong the frequency is.`,
    show`The dashed sine wave grows taller, around its middle line.``25%`,
    say`The second is the phase. It says where the cycle of the frequency starts.`,
    show`The dashed sine wave slides to the side, and keeps its height.``25%`,

    paragraph`An inverse STFT lays one piece of wave for each frame, and the overlapping pieces add up to the wave.`({
      sources: [
        "how-speech-is-made/notes.md",
        "../src/aula_voice/model.py",
        "../src/aula_voice/config.py",
      ],
    }),
    say`An inverse short-time Fourier transform, or inverse STFT, turns these numbers back into wave.`,
    show`The dashed sine wave becomes one short piece of wave, drawn thin, dashed and grey with soft edges. It is a schematic piece, not data.``25%`,
    say`Each frame gives one piece, four frames long. The next piece starts one frame later, so the pieces overlap, like roof tiles. These pieces are schematic, and drawn larger than the scale of the axis.`,
    show`More pieces of the same length appear in a row, thin, dashed and grey, each one a quarter of its length to the right of the one before. They overlap.``25%`,
    say`The pieces add up to the wave.`,
    show`The pieces shrink toward the middle line and merge into the green outline of the wave of main-plain, which is drawn from left to right as the pieces pass. Then no piece is left.``100%`,

    paragraph`The head has no noise input, so it adds no random part.`({
      sources: [
        "how-speech-is-made/notes.md",
        "../docs/model.md",
        "../src/aula_voice/model.py",
      ],
    }),
    say`The head has no noise input, so it adds no random part.`,
    show`Small dots flow along the arrows from the state of B and from the three curves into the head box. No other arrow goes in.``25%`,
    say`The same curves give the same wave.`,
    show`The dots flow in again. A second green outline is traced over the first, and it matches it exactly.``25%`,
  ],
});
