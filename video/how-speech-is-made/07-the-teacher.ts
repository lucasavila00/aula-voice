import { defineChapter, say, show } from "@beff/aula";

import { paragraph } from "./kit.ts";

export default defineChapter({
  heading: "The teacher",
  metaphor: "a student who learns from a teacher, with a note-taker between them whose notes can differ from the teacher's work.",
  rows: () => [
    paragraph`Each training of the student is a run; the student of this video is run 1, at 300,000 steps. In run 1 the student learns from another model, Kokoro: from its audio and a duration for each token, and it learns the pitch, voicing and energy of that audio.`({
      sources: [
        "how-speech-is-made/notes.md",
        "../docs/model.md",
        "../README.md",
        "../src/aula_voice/data/kokoro.py",
        "../src/aula_voice/samples.py",
      ],
    }),
    say`The student learns from a teacher, not from people: a model called Kokoro, with an Apache two point oh license.`,
    show`At the top, two boxes appear with a wide gap between them: the box Kokoro on the left, with its voice bf_emma, v1.0 and Apache-2.0 under it, and the box student on the right.``25%`,
    say`Each training is a run. This video shows run 1, at three hundred thousand steps.`,
    show`The name run 1 appears under the student box.``25%`,
    say`Kokoro gives it audio, and a duration for each token. For one sentence: We walked along the river until it got dark.`,
    show`Two rows come out of the Kokoro box and fill the width below it, each with a short name at its left: Kokoro's wave as a green outline, and Kokoro's token strip as violet boxes. Both are real data of the sentence.``40%`,
    say`The student learns to copy both, and the pitch, voicing and energy of the audio.`,
    show`A brace closes the two rows at their right end. An arrow goes from the brace up into the student box.``40%`,

    paragraph`Kokoro's duration windows are one token late: the window of a token holds the sound of the next token. aula voice measured this against the voicing of RMVPE, a pitch tracker.`({
      sources: [
        "how-speech-is-made/notes.md",
        "../src/aula_voice/data/phonevoice.py",
        "../docs/model.md",
      ],
    }),
    say`Take the word got. Each token has a window of frames.`,
    show`The brace, the arrow and the two rows leave. The token strip grows until five tokens fill the width: the tokens of the word got and the spaces around it, five violet boxes as wide as their windows, each with its own symbol inside.``40%`,
    say`But Kokoro is one token late: each window holds the sound of the next token.`,
    show`Each symbol slides one box to the left, so each box now holds the symbol of the next token. The first symbol leaves at the left edge and a new symbol enters at the right edge.``50%`,
    say`aula voice measured this against the voicing of RMVPE, a pitch tracker.`,

    paragraph`In run 1 a pitch tracker, pYIN, measured the pitch labels on Kokoro's audio; against Kokoro's own pitch curve, pYIN has gaps and its last stretch ends before Kokoro's, and RMVPE, the tracker of run 2, jumps above it at its last frame and then stops; run 4 learns from Kokoro's own curve and uses no tracker.`({
      sources: [
        "how-speech-is-made/notes.md",
        "../docs/model.md",
        "../src/aula_voice/data/prosody.py",
        "../src/aula_voice/data/kokoro.py",
        "../src/aula_voice/samples.py",
        "../src/aula_voice/listen.py",
      ],
    }),
    say`In run 1, a tracker called pYIN measured the pitch on Kokoro's audio.`,
    show`The five boxes leave. Out of the Kokoro box, Kokoro's wave grows as a green outline across the width. Under it a pitch plot opens, and a red curve, the labels of pYIN, draws in it with the name pYIN beside it.``40%`,
    say`Kokoro also computes its own pitch curve. Here it is, in amber.`,
    show`In the same plot, behind the red curve, Kokoro's own pitch curve draws in amber, with the name Kokoro beside it.``40%`,
    say`The red curve has gaps. Its last stretch ends a tenth of a second before Kokoro's.`,
    say`RMVPE is another tracker. It jumps above Kokoro's curve, then stops.`,
    show`Under the first plot, a copy of the amber curve grows into a second plot. A red curve, the labels of RMVPE, draws in it with the name RMVPE beside it: it follows the amber curve, has gaps in the middle, jumps above the amber curve at its last frame, and ends.``40%`,
    say`Run 4 learns from Kokoro's own curve instead. No tracker.`,
    show`The red curves and the second plot leave. The amber pitch curve stays, and an arrow carries it from the right end of the plot up into the student box.``40%`,

    paragraph`The pitch curves of run 1 (pYIN labels) and of run 2 (RMVPE labels) have gaps too, where their voicing is off; Kokoro's own curve is not clean either: it stays voiced to the end where the wave is almost flat, and a later run, run 5, takes the voicing from the sounds.`({
      sources: [
        "how-speech-is-made/notes.md",
        "../docs/model.md",
        "../src/aula_voice/data/phonevoice.py",
        "../src/aula_voice/listen.py",
      ],
    }),
    say`Here are run 1, from pYIN, and run 2, from RMVPE.`,
    show`The arrow leaves. The amber plot moves up under the wave and shrinks to the top of three pitch rows. All rows share one time axis, and each curve keeps its own timing.``40%`,
    say`Run 1 has gaps too, where its voicing is off.`,
    show`In the second row, the pitch curve of run 1 draws in amber, with the name run 1 and pYIN beside it.``40%`,
    say`So does run 2.`,
    show`In the third row, the pitch curve of run 2 draws in amber, with the name run 2 and RMVPE beside it.``40%`,
    say`Kokoro's own curve is not clean: it stays voiced to the end, where its wave is almost flat. So run 5 takes the voicing from the sounds.`,
  ],
});
