import { defineChapter, say, show } from "@beff/aula";

import { paragraph } from "./kit.ts";

export default defineChapter({
  heading: "In short",
  metaphor: "a row of the objects of the video, from the tokens to the wave, each in its place in the chain.",
  rows: () => [
    paragraph`The text becomes tokens, and the model gives each token a length in frames.`({
      sources: [
        "how-speech-is-made/notes.md",
        "../src/aula_voice/text.py",
        "../src/aula_voice/model.py",
        "../src/aula_voice/config.py",
      ],
    }),
    say`Here is the video in short. First, the text.`,
    show`Layout of the chapter. The metaphor is a row of the objects, in the order that the video made them, each one drawn as in its own chapter: token strip, three curves, head, wave. The chain is one row, from left to right: token strip, three curves, head, wave. The strip, the curve column and the wave are each 3.2 units wide, with 218 frames across that width, so a frame has the same width in each (about 190 px at 480p for each object, against the 2.2 units of chapter 8, which already reads); the head box is 1 unit wide; the gaps are 0.55. The row is centred under the heading. First move: in the left column, the sentence of main-plain fades in, one line after another (not written on), as three stacked lines, "She keeps the", "fresh bread on" and "the top shelf.". Nothing else is on screen. Texts on screen: 3.``25%`,
    say`It becomes tokens, one for each sound, mark or space, with a pad at each end.`,
    show`The three lines fade into the token strip of main-plain, in the same place of the left column: violet boxes of equal width with no symbols (schematic), and a faint box at each end for the pads. The name tokens appears above the strip. The three lines leave. Texts on screen: 1.``50%`,
    say`The model gives each token a length, in frames.`,
    show`The boxes stretch and shrink from equal width to their real lengths in main-plain, as the kit draws them from curves.json. The pad boxes stay at the ends. Texts on screen: 1.``100%`,
    say`A frame is twelve and a half milliseconds.`,

    paragraph`For each frame the model makes three curves, pitch, voicing and energy, and a head makes the wave from them and from the sounds of each frame.`({
      sources: [
        "how-speech-is-made/notes.md",
        "../src/aula_voice/model.py",
        "../src/aula_voice/config.py",
      ],
    }),
    say`For each frame, the model makes three curves.`,
    show`A grey arrow grows from the right end of the token strip, to the right, into the middle column. At its end, three thin baselines appear, stacked: the places of the three curves, at the same scale as the strip (the same width for 218 frames). No name yet. Texts on screen: 1.``25%`,
    say`Pitch is how high the voice is.`,
    show`The amber pitch curve of main-plain draws in, left to right, on the top baseline, on the octave axis, with its gaps. The name pitch appears over its left end. Texts on screen: 2.``50%`,
    say`Voicing says which frames are voiced.`,
    show`The teal voicing bar of main-plain grows on the middle baseline, in the same frames as the pitch curve. The name voicing appears over its left end. Texts on screen: 3.``50%`,
    say`Energy is how loud each frame is.`,
    show`The blue energy curve of main-plain draws in, left to right, on the bottom baseline. The name energy appears over its left end. Texts on screen: 4.``50%`,
    say`A head takes the three curves and the sounds of each frame`,
    show`A grey box grows from the right edge of the curve column, to the right of the curves, with the name head in it. From the right end of each curve a thin line of its own colour (amber, teal, blue) runs to the left side of the box and ends in an arrowhead. A thin dashed grey line leaves the token strip, runs under the curve column and goes up into the bottom of the box, as chapter 1 feeds the tokens to the head (the sounds of each frame). The grey arrow and the baselines stay. Texts on screen: 5.``100%`,
    say`and makes the wave.`,
    show`The green wave of main-plain grows out of the right edge of the head box, left to right, as a mirrored outline, at the same width as the token strip. The name wave appears above it. Texts on screen: 6.``100%`,

    paragraph`This model, run 1, is the student of a teacher, Kokoro, whose audio and token lengths it copies. It is small. On the same machine, with the same checkpoint and PyTorch, the same tokens give the same wave.`({
      sources: [
        "how-speech-is-made/notes.md",
        "../README.md",
        "../docs/model.md",
        "../src/aula_voice/model.py",
        "../src/aula_voice/data/kokoro.py",
        "../src/aula_voice/samples.py",
        "../tests/test_samples.py",
      ],
    }),
    say`This model is the student, run one.`,
    show`As in chapter 8, the model becomes one box, in this order. First the three curves slide to the right into the head box, which is at the right of the curve column (centre x about 1.9), and fade out as they enter it. Then the head box moves left to the centre, between the strip and the wave (x = 0), and grows into the model box: a grey outline of 3 px and a faint grey fill, the look of chapter 8's model box (and of chapter 1's head box that it grows from), 1.4 wide and 3.8 tall, with its top above the row and its body under it (room for a second row). Its name head changes to model, at size 26. The names pitch, voicing and energy, the three lines into the head, the dashed line and the baselines leave with the curves. Last, the grey arrow of the strip grows longer until it reaches the left side of the box, at the height of the strip, and a second arrow grows from the right side of the box to the left end of the wave. Texts on screen: 3.``100%`,
    say`It learns from a teacher, Kokoro.`,
    show`A grey box named Kokoro fades in above the model box. An arrow grows from the bottom of the Kokoro box down into the top of the model box, the direction of chapter 7's arrow (training: Kokoro to the student). Chapter 7 draws its Kokoro box with bf_emma and Apache-2.0 under it; this one has only the name. If chapter 7 has a box helper when it has its pictures, the animator reuses it. Texts on screen: 4.``40%`,
    say`It copies the audio of Kokoro, and the length of each token.`,
    say`It is small, about eight point four million parameters.`,
    say`It adds no random part, so on the same machine,`,
    show`As in chapter 8: a copy of the token strip lifts from the strip and settles in a second row under it, inside the height of the model box. An arrow grows from the copy into the left side of the model box. Texts on screen: 4. The Kokoro box and its arrow stay.``100%`,
    say`the same tokens give the same wave.`,
    show`An arrow grows from the right side of the model box, at the height of the copy, and a second wave grows from its end, left to right, under the first wave, on the same scale. Its input is the copy of the strip (the same tokens). It is the same main-plain data drawn twice, to show the idea, as in chapter 8. Texts on screen: 4. The Kokoro box and its arrow stay.``100%`,

    paragraph`The recap ends on the whole chain, from the tokens to the wave.`({
      sources: ["recap"],
    }),
    say`That is the chain, from the tokens to the wave.`,
    show`The copy of the strip, its arrow, the second arrow, the second wave, the Kokoro box and its arrow fade out. The whole chain stays, from left to right: the token strip, an arrow, the model box, an arrow, the wave. The text of the sentence is not on screen in this picture: the strip stands for it (accepted). Texts on screen: 3.``25%`,
  ],
});
