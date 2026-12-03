import { defineChapter, say, show } from "@beff/aula";

import { paragraph } from "./kit.ts";

export default defineChapter({
  heading: "Durations",
  metaphor: "a row of planks on a ruler: each plank is as long as its token.",
  rows: () => [
    paragraph`The duration predictor gives each token a whole number of frames, and the model repeats the state of the token for that many frames.`({
      sources: [
        "how-speech-is-made/notes.md",
        "../src/aula_voice/model.py",
        "../src/aula_voice/config.py",
      ],
    }),
    say`The duration predictor gives each token a length. A pad token marks each end.`,
    show`the token strip of the plain sample grows from left to right along a ruler, one violet box for each token, each box as wide as its length, with a faint pad box at each end``40%`,
    say`A length is a whole number of frames. A frame is twelve and a half milliseconds, so eighty make a second.`,
    show`two ticks of the ruler, at eighty and at one hundred sixty frames, are marked with one second and two seconds``25%`,
    say`The model repeats the state of each token for that many frames: two here, six here.`,
    show`two boxes of the strip, a two-frame box and the six-frame box of the vowel in fresh, lift out of the strip and grow larger, each showing its symbol, and a divider splits each into its frames, two cells and six cells, with their numbers below``50%`,

    paragraph`One change: every token between the pads gets the same length, as near as whole frames allow, and both samples have the same number of frames.`({
      sources: ["how-speech-is-made/notes.md", "how-speech-is-made/curves.json"],
    }),
    say`Now change only the lengths.`,
    show`the two lifted boxes go back into the strip, and a copy of the strip drops to a second row on the same ruler``25%`,
    say`Every token between the pads gets the same length, as near as whole frames allow: four or five. The pads keep theirs.`,
    show`the boxes of the second row change width until all the boxes between the pads are equal, while the boxes of the first row stay as they are``50%`,
    say`Both rows are two hundred eighteen frames long.`,
    show`a bracket spans the full width of both rows, from the first frame to the last, with its number of frames``25%`,

    paragraph`The pitch, voicing and energy curves have another shape in time when only the lengths change: in the plain sample pitch and voicing end before the two long boxes and the energy falls to its floor inside the first, and with equal lengths pitch and voicing go on to near the end and the energy falls to its floor only in the last fifteen frames.`({
      sources: [
        "how-speech-is-made/notes.md",
        "how-speech-is-made/curves.json",
        "../src/aula_voice/model.py",
      ],
    }),
    say`What changes when only the lengths change?`,
    say`The model makes three curves, one value for each frame. Pitch is height. Voicing marks which frames are voiced, and the pitch line is drawn only on those. Energy is loudness.`,
    show`three plots appear below the rows on the same ruler, one for pitch, one for voicing and one for energy, each with the grey curve of the plain sample``40%`,
    say`In the plain sample, pitch and voicing end before the two wide boxes, and the energy falls to its floor inside the first.`,
    say`With equal lengths, pitch and voicing go on to near the end, and the energy falls to its floor only in the last fifteen frames.`,
    show`the curves of the equal sample draw from left to right on the grey curves, pitch in amber, voicing in teal and energy in blue``60%`,

    paragraph`The head makes the wave from the curves. The wave of the plain sample goes flat inside its last two tokens before the end pad, which are very long here, and the wave of the equal sample runs almost to the end.`({
      sources: [
        "how-speech-is-made/notes.md",
        "how-speech-is-made/curves.json",
        "../src/aula_voice/model.py",
      ],
    }),
    say`From the curves, the head makes the wave.`,
    show`the plots fade out, and under each row the green wave of its sample grows from left to right on the same ruler``50%`,
    say`In the plain sample the wave goes flat inside the last two tokens before the end pad. They are very long here: forty-seven frames and sixteen.`,
    show`a bracket under the last two boxes of the first row, the f box and the full stop box just before the end pad, marks them with their numbers of frames, forty-seven and sixteen, above the flat end of the wave``25%`,
    say`With equal lengths, each token has four or five frames, and the wave runs almost to the end.`,

    paragraph`The lengths are numbers that the model predicts, and they set where each token sits in time.`({
      sources: [
        "how-speech-is-made/notes.md",
        "../src/aula_voice/model.py",
        "how-speech-is-made/curves.json",
      ],
    }),
    say`The model predicts each length. Change the lengths, and the same token lands at another frame.`,
    show`the bracket and the waves fade out, and two thin lines join the box of the vowel in fresh in the first row to its box in the second row, the box showing its symbol``40%`,
  ],
});
