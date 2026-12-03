import { defineChapter, say, show } from "@beff/aula";

import { paragraph } from "./kit.ts";

export default defineChapter({
  heading: "Durations",
  metaphor: "a row of planks on a ruler: each plank is as long as its sound.",
  rows: () => [
    paragraph`The duration predictor gives each token a whole number of frames, and the model repeats the token for that many frames.`({
      sources: [
        "how-speech-is-made/notes.md",
        "../src/aula_voice/model.py",
        "../src/aula_voice/config.py",
      ],
    }),
    say`The duration predictor gives each sound in the sentence a length.`,
    show`the token strip of the plain sample grows from left to right along a ruler, one violet box for each sound, each box as wide as its length, the two faint pad boxes at the ends``40%`,
    say`A length is a whole number of frames, at least one. A frame is twelve and a half milliseconds, so eighty frames make one second.`,
    show`two ticks of the ruler, at eighty and at one hundred sixty frames, are marked with one second and two seconds``25%`,
    say`The model repeats each sound for that many frames. This sound gets two, and this one gets six.`,
    show`two boxes of the strip, a short one and a longer one, lift out of the strip and grow larger, and a divider splits each into its frames, two cells and six cells, with their numbers below``50%`,

    paragraph`One change: every token between the pads gets the same length, and the total stays 218 frames.`({
      sources: ["how-speech-is-made/notes.md", "how-speech-is-made/curves.json"],
    }),
    say`Now change only the lengths.`,
    show`the two lifted boxes go back into the strip, and a copy of the strip drops to a second row on the same ruler``25%`,
    say`The two faint boxes are pads. They keep their length. Every sound between them gets the same length, four or five frames.`,
    show`the boxes of the second row change width until all the boxes between the pads are equal, while the boxes of the first row stay as they are``50%`,
    say`The total stays two hundred eighteen frames.`,
    show`a bracket spans the full width of both rows, from the first frame to the last, with its number of frames``25%`,

    paragraph`With only the lengths changed, the wave has another shape in time: it is flat at the end in the plain sample and goes on almost to the end in the equal sample.`({
      sources: ["how-speech-is-made/notes.md", "how-speech-is-made/curves.json"],
    }),
    say`What changes when only the lengths change?`,
    show`under each row, the green wave of its sample grows from left to right on the same ruler, the plain wave under the first row and the equal wave under the second``50%`,
    say`The wave takes another shape in time. In the plain sample the last stretch is flat. With equal lengths, it goes on almost to the end.`,

    paragraph`The pitch, voicing and energy curves of the two samples have different shapes in time: in the plain sample they stop or drop before the end, and with equal lengths they go on until near the end.`({
      sources: [
        "how-speech-is-made/notes.md",
        "how-speech-is-made/curves.json",
        "../src/aula_voice/model.py",
      ],
    }),
    say`The model makes three curves, one value for each frame: pitch, voicing and energy.`,
    show`the waves fade out, and three plots appear below the rows on the same ruler, one for pitch, one for voicing and one for energy, each with the grey curve of the plain sample``40%`,
    say`With equal lengths, each curve takes a new shape in time.`,
    show`the curves of the equal sample draw from left to right on the grey curves, pitch in amber, voicing in teal and energy in blue``60%`,
    say`In the plain sample the pitch and the voicing stop before the last long box, and the energy drops early. With equal lengths, all three go on until near the end.`,

    paragraph`The lengths are numbers that the model predicts, and they set where each sound sits in time; the pattern of short and long lengths is the rhythm.`({
      sources: [
        "how-speech-is-made/notes.md",
        "../src/aula_voice/model.py",
        "how-speech-is-made/curves.json",
      ],
    }),
    say`The lengths are numbers that the model predicts. They set where each sound sits in time.`,
    show`the curves and plots fade out, and two thin lines join the same sound in the first row and in the second row, showing where that sound sits in each``40%`,
    say`The real model gives a short sound few frames, and a long sound many. That pattern of short and long is the rhythm.`,
  ],
});
