import { defineChapter, say, show } from "@beff/aula";

import { paragraph } from "./kit.ts";

export default defineChapter({
  heading: "The head",
  metaphor:
    "a roof laid with overlapping tiles: a state and three curves go in on the left, and each frame lays one tile on the right. The tiles overlap, and together they make the wave.",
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
    say`It gets the state of frame transformer B, the one just before the head.`,
    show`A small grey block "state of B" appears on the left of the head box, with space under it for the three curves, and an arrow goes from it into the head box.``25%`,
    say`It also gets a pitch, a voicing and an energy for every frame.`,
    show`The three curves of main-plain slide in from where chapter 5 drew them, and stack on the left under the state block, on one time axis: the amber pitch curve, the teal voicing bar and the blue energy curve, each with its one word name. An arrow goes from each into the head box.``25%`,

    paragraph`For each frame, the head gives a magnitude and a phase for each of 601 frequencies.`({
      sources: [
        "how-speech-is-made/notes.md",
        "../src/aula_voice/model.py",
        "../src/aula_voice/config.py",
        "../docs/model.md",
      ],
    }),
    say`Inside, the head has eight blocks. Each one looks at a frame and its neighbours.`,
    show`The head box splits into three parts: a small input end where the arrows go in, a row of eight thin blocks, and a small output end on the right. The arrows stay.``25%`,
    say`The whole head holds about three point eight million parameters.`,
    say`For each frame, it gives two numbers for each of six hundred and one frequencies. Here is one frequency, as a schematic sine wave.`,
    show`A thin dashed grey sine wave comes out of the right edge of the head box, the output end of the head. It is one frequency, a schematic drawing and not data. A few faint copies of the sine, of other frequencies, are stacked behind it, and the text "601 frequencies" is written beside the stack.``25%`,
    say`The first number is the magnitude. It says how strong the frequency is.`,
    show`The dashed sine wave grows taller, around its middle line.``25%`,
    say`The second is the phase. It says where the cycle of the frequency starts.`,
    show`The dashed sine wave slides to the side, and keeps its height.``25%`,

    paragraph`An inverse STFT lays one piece of wave for each frame, and the overlapping pieces add up to the wave, with no random part added.`({
      sources: [
        "how-speech-is-made/notes.md",
        "../src/aula_voice/model.py",
        "../src/aula_voice/config.py",
        "../docs/model.md",
      ],
    }),
    say`At its end, the head runs an inverse short-time Fourier transform, or inverse STFT. It turns these numbers back into wave.`,
    show`To the right of the head box, the axis of the wave appears: a thin baseline with a tick for each frame. The dashed sine wave travels there and becomes one thin solid grey piece of wave with soft edges, centred on the first frame of the axis. It is a schematic piece, not data.``25%`,
    say`The head has no noise input, so it adds no random part.`,
    say`Each frame gives one piece, four frames long. The next starts one frame later, so they overlap, like roof tiles. Here is a magnified stretch of the axis.`,
    show`A bracket over about ten frames of the axis opens into a magnified strip of that stretch: a schematic zoom. The first piece is copied, and the copy slides one frame to the right. Each new piece comes from the first one in the same way, thin and solid, so that four pieces overlap in each place and the overlap can be read.``25%`,
    say`There is one piece for each frame. These pieces are schematic, and taller than real, to be seen.`,
    show`The zoom closes. The row of pieces runs across the whole axis of the wave as a dense band, each piece still four frames wide. Only the height of a piece is larger than real.``25%`,
    say`The pieces add up to the wave.`,
    show`The pieces shrink toward the middle line and merge into the green outline of the wave of main-plain, which is drawn from left to right as the pieces pass. Then no piece is left.``100%`,
  ],
});
