import { defineChapter, say, show } from "@beff/aula";

import { paragraph } from "./kit.ts";

export default defineChapter({
  heading: "The teacher",
  metaphor: "a student who learns from a teacher, with a note-taker between them that can write a wrong note.",
  rows: () => [
    paragraph`The student learns from another model, Kokoro, not from people: Kokoro gives it audio, a duration for each token and pitch, and the student learns to make the same.`({
      sources: [
        "how-speech-is-made/notes.md",
        "../docs/model.md",
        "../README.md",
        "../src/aula_voice/data/kokoro.py",
      ],
    }),
    say`The student has a teacher. It is not a person. It is another model, Kokoro.`,
    show`At the top, two boxes appear with a wide gap between them: the box Kokoro on the left, with its voice bf_emma and v1.0 under it, and the box student on the right.``25%`,
    say`Kokoro has an Apache two point oh license.`,
    say`It gives the student three things: its audio, a duration for each token, and its pitch.`,
    show`Three rows come out of the Kokoro box and fill the width below it, each with a short name at its left: Kokoro's wave as a green outline, Kokoro's token strip as violet boxes, and Kokoro's pitch curve as an amber line. All three are real data of the sentence.``40%`,
    say`The student learns to make the same durations, pitch, voicing, energy and wave.`,
    show`A brace closes the three rows at their right end. An arrow goes from the brace up into the student box.``40%`,

    paragraph`Kokoro's duration windows are one token late: the window of a token holds the sound of the next token (measured by aula voice).`({
      sources: [
        "how-speech-is-made/notes.md",
        "../src/aula_voice/data/phonevoice.py",
        "../docs/model.md",
      ],
    }),
    say`One detail about the durations. Each token has a window of frames.`,
    show`The brace and the arrow leave, and so do the wave row and the pitch row. The token strip grows until six tokens of the sentence fill the width: six violet boxes as wide as their windows, each with its own symbol inside.``40%`,
    say`But Kokoro is one token late. The window of a token holds the sound of the next token.`,
    show`Each symbol slides one box to the left, so each box now holds the symbol of the next token. The first symbol leaves at the left edge and a new symbol enters at the right edge.``50%`,
    say`aula voice measured this.`,

    paragraph`In the older runs the pitch labels came from a pitch tracker that works on Kokoro's audio, and a tracker can be wrong: on one sentence, pYIN stops early and RMVPE jumps to a wrong value and then stops.`({
      sources: [
        "how-speech-is-made/notes.md",
        "../docs/model.md",
        "../src/aula_voice/data/prosody.py",
      ],
    }),
    say`Pitch is harder. In the older runs, a pitch tracker worked it out from Kokoro's audio.`,
    show`The six boxes leave. Out of the Kokoro box grows a wide plot of Kokoro's pitch curve in amber, with its time axis, named pitch. This is the sentence of the teacher sample, real data.``40%`,
    say`The tracker pYIN follows the curve, but at the end of the sentence it stops early.`,
    show`A red curve, the labels of pYIN, draws over the amber one with the name pYIN beside it. It follows the amber curve, then ends before the amber curve does, at the end of the sentence.``40%`,
    say`The tracker RMVPE jumps to a wrong value. Then it stops too.`,
    show`Under the first plot, a copy of the amber curve grows from it into a second plot. A red curve, the labels of RMVPE, draws over it with the name RMVPE beside it: it follows the amber curve, jumps to a high value near the end, falls back, and ends before the amber curve does.``40%`,

    paragraph`Run 4 does not use a tracker: it learns from Kokoro's own pitch, an extra output of the Kokoro graph.`({
      sources: ["how-speech-is-made/notes.md", "../docs/model.md", "../src/aula_voice/data/kokoro.py"],
    }),
    say`Run 4 has no tracker. It learns from Kokoro's own pitch, an extra output of the Kokoro graph.`,
    show`The red curves and the second plot leave. The amber pitch curve stays, and an arrow carries it from the right end of the plot up into the student box.``40%`,

    paragraph`The pitch curves of the student on the same sentence, from run 1 (pYIN labels) and run 2 (RMVPE labels), against Kokoro's: the curves of the student have many gaps, and Kokoro's has one.`({
      sources: ["how-speech-is-made/notes.md", "../docs/model.md"],
    }),
    say`Here is what the student made from each kind of label, on the same sentence.`,
    show`The arrow leaves. Kokoro's amber plot moves up and shrinks to the top of three rows, with the time axis shared by all of them.``40%`,
    say`Run 1 learned from pYIN. Its curve has many gaps. Kokoro's has one.`,
    show`In the second row, the pitch curve of run 1 draws in amber, with the name run 1 and pYIN beside it. It has many gaps, where the Kokoro curve above it has one.``40%`,
    say`Run 2 learned from RMVPE. Its curve has many gaps too.`,
    show`In the third row, the pitch curve of run 2 draws in amber, with the name run 2 and RMVPE beside it. It has many gaps too.``40%`,
  ],
});
