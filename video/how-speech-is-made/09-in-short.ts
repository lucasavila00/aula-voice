import { defineChapter, say, show } from "@beff/aula";

import { paragraph } from "./kit.ts";

export default defineChapter({
  heading: "In short",
  metaphor: "the objects of the video side by side.",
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
    show`In the left column, under the heading, the sentence of main-plain appears as three stacked lines, "She keeps the", "fresh bread on" and "the top shelf.". Nothing else is on screen. Texts on screen: 3.``25%`,
    say`It becomes tokens, one for each sound, mark or space, with a pad at each end.`,
    show`The three lines fade into the token strip of main-plain, in the same place of the left column: violet boxes of equal width with no symbols (schematic), and a faint box at each end for the pads. The name tokens appears under the strip. The three lines leave. Texts on screen: 1.``50%`,
    say`The model gives each token a length, how long its sound lasts, in frames.`,
    show`The boxes stretch and shrink from equal width to their real lengths in main-plain, as the kit draws them from curves.json. The pad boxes keep their place at each end. Texts on screen: 1.``100%`,
    say`A frame is twelve and a half milliseconds.`,

    paragraph`For each frame the model makes three curves, pitch, voicing and energy, and a head makes the wave from them.`({
      sources: [
        "how-speech-is-made/notes.md",
        "../src/aula_voice/model.py",
        "../src/aula_voice/config.py",
      ],
    }),
    say`For each frame, the model makes three curves.`,
    show`A grey arrow grows from the right end of the token strip, to the right, into the middle column. At its end, three thin baselines appear, stacked: the places of the three curves, one on the same time axis as the strip. No name yet. Texts on screen: 1.``25%`,
    say`Pitch is how high the voice is.`,
    show`The amber pitch curve of main-plain draws in, left to right, on the top baseline, on the octave axis, with its gaps. The name pitch appears over its left end. Texts on screen: 2.``50%`,
    say`Voicing says which frames are voiced.`,
    show`The teal voicing bar of main-plain grows on the middle baseline, in the same frames as the pitch curve. The name voicing appears over its left end. Texts on screen: 3.``50%`,
    say`Energy is how loud each frame is.`,
    show`The blue energy curve of main-plain draws in, left to right, on the bottom baseline. The name energy appears over its left end. Texts on screen: 4.``50%`,
    say`A head takes the three curves`,
    show`A grey box grows from the right edge of the curve column, to the right of the curves, with the name head in it. From the right end of each curve a thin line of its own colour (amber, teal, blue) runs to the left side of the box and ends in an arrowhead. The grey arrow and the baselines stay. Texts on screen: 5.``25%`,
    say`and makes the wave.`,
    show`The green wave of main-plain grows out of the right edge of the head box, left to right, as a mirrored outline, at the same size as the token strip. The name wave appears under it. Texts on screen: 6.``50%`,

    paragraph`The model is the student of a teacher, Kokoro, whose audio and token lengths it copies. It is small, and it gives the same wave for the same tokens.`({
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
    say`The model is the student. It learns from a teacher, Kokoro.`,
    show`A grey box named Kokoro slides down from the top edge, to the middle of the picture above the curves and the head. Nothing else moves. Texts on screen: 7.``25%`,
    say`It copies the audio of Kokoro, and the length of each token.`,
    show`Two thin grey lines leave the Kokoro box, one to the left and one to the right. The left one runs down and ends with an arrowhead on top of the token strip, the lengths. The right one runs down and ends with an arrowhead on top of the wave, the audio. Texts on screen: 7.``40%`,
    say`It is small, about eight point four million parameters.`,
    show`The Kokoro box and its two lines leave, upward and out of the picture. A thin grey outline, with no fill, grows from the edge of the head box outward, until it closes the token strip, the three curves, the head and the wave, and the room under the wave for a second wave: the whole model as one box, as in chapter 8. The label 8.4M parameters appears at its top right. Texts on screen: 7.``40%`,
    say`It adds no random part, so the same tokens give the same wave each time.`,
    show`A copy of the wave lifts from the wave and settles under it, inside the outline, on the same scale and with the same shape. An equals sign appears between the two waves. It is the same main-plain data drawn twice, to show the idea, as in chapter 8. Texts on screen: 8.``40%`,

    paragraph`The recap ends on the whole chain, from the text to the wave.`({
      sources: ["recap"],
    }),
    say`That is the chain, from the text to the wave.`,
    show`The copy of the wave and the equals sign fade out. The whole chain stays inside the outline, from left to right: the token strip, the three curves, the head and the wave. Texts on screen: 7.``25%`,
  ],
});
