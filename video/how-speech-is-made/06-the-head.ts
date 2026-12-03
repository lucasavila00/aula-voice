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

    paragraph`For each frame, the head gives a magnitude and a phase for each of 601 sine waves, its frequencies.`({
      sources: [
        "how-speech-is-made/notes.md",
        "../src/aula_voice/model.py",
        "../src/aula_voice/config.py",
        "../docs/model.md",
      ],
    }),
    say`Inside, the head has eight blocks. They turn those inputs into numbers.`,
    show`The head box splits into three parts: a small input end where the arrows go in, a row of eight thin blocks, and a small output end on the right. The arrows stay.``25%`,
    say`It holds about three point eight million parameters.`,
    say`A sine wave is a smooth wave that repeats.`,
    show`A thin dashed grey sine wave comes out of the right edge of the head box, the output end of the head. It is a schematic drawing and not data.``25%`,
    say`For each frame, the head gives six hundred and one of them, from slow to fast. Their speeds are the frequencies.`,
    show`A few faint dashed copies of the sine, of other speeds, appear stacked behind it, and the text "601 frequencies" is written beside the stack.``25%`,
    say`Each one has a magnitude. It says how strong the sine is.`,
    show`The dashed sine wave grows taller, around its middle line.``25%`,
    say`Each one has a phase. It says where its cycle starts.`,
    show`The dashed sine wave slides to the side, and keeps its height.``25%`,

    paragraph`An inverse STFT adds the sines of each frame into one piece of wave, and the overlapping pieces add up to the wave, with no random part added.`({
      sources: [
        "how-speech-is-made/notes.md",
        "../src/aula_voice/model.py",
        "../src/aula_voice/config.py",
        "../docs/model.md",
      ],
    }),
    say`At its end, the head runs an inverse short-time Fourier transform, or inverse STFT. For each frame, it adds the sines up into one piece of wave.`,
    show`To the right of the head box, the axis of the wave appears: a faint ruler over the whole axis, with no tick for each frame. The addition happens at the output end of the head: the faint sines slide onto the dashed one there and add up into a single thin solid grey piece of wave. The piece fades at its edges, which is the window. The piece then travels onto the axis, centred on the first frame. It is a schematic piece, not data.``25%`,
    say`The head has no noise input, so it adds no random part.`,
    say`Each piece is four frames long, and the next starts one frame later. They overlap, like roof tiles. Here is an enlarged stretch of the axis. The pieces are schematic.`,
    show`A bracket over about ten frames from the middle of the axis opens into an enlarged strip of that stretch: a schematic zoom, with a tick for each frame, drawn only inside the strip. The first piece is copied, and the copy slides one frame to the right. Each new piece comes from the first one in the same way, thin and solid, a little different in height and phase, and each one a step higher than the one before in a cycle of four steps, like roof tiles, so that the overlap can be read. The pieces at both ends of the strip clipped, so that up to four pieces overlap in each place.``25%`,
    say`The green line is their sum.`,
    show`A thin green line is drawn under the overlapping pieces, left to right across the strip. It is the sum of the pieces.``25%`,
    say`There is one piece for each frame. Their height is schematic.`,
    show`The zoom closes. The row of pieces runs across the whole axis of the wave as a dense band, each piece still four frames wide. Only the height of a piece is schematic.``25%`,
    say`The pieces add up to the wave.`,
    show`The dense band collapses into the green outline of the wave of main-plain: the outline is the sum of the pieces, drawn from left to right as the band passes. Then no piece is left.``100%`,
  ],
});
