import { defineChapter, say, show } from "@beff/aula";

import { paragraph } from "./kit.ts";

export default defineChapter({
  heading: "The teacher",
  metaphor: "a student who learns from a teacher, with a note-taker between them whose notes can differ from the teacher's work.",
  rows: () => [
    paragraph`Each training of the student is a run; the student of this video is run 1. In every run the student learns from another model, Kokoro: from its audio and a duration for each token, and it learns the pitch, voicing and energy of that audio.`({
      sources: [
        "how-speech-is-made/notes.md",
        "../docs/model.md",
        "../README.md",
        "../src/aula_voice/data/kokoro.py",
      ],
    }),
    say`The student learns from a teacher, not from people: a model called Kokoro.`,
    show`At the top, two boxes appear with a wide gap between them: the box Kokoro on the left, with its voice bf_emma and v1.0 under it, and the box student on the right.``25%`,
    say`Each training of the student is a run. This video shows run 1.`,
    show`The name run 1 appears under the student box.``25%`,
    say`Kokoro gives it audio, and a duration for each token.`,
    show`Two rows come out of the Kokoro box and fill the width below it, each with a short name at its left: Kokoro's wave as a green outline, and Kokoro's token strip as violet boxes. Both are real data of one sentence.``40%`,
    say`The student learns to copy both. It learns pitch, voicing and energy from the audio.`,
    show`A brace closes the two rows at their right end. An arrow goes from the brace up into the student box.``40%`,
    say`Kokoro's weights are Apache two point oh.`,

    paragraph`Kokoro's duration windows are one token late: the window of a token holds the sound of the next token. aula voice measured this against the voicing of a pitch tracker.`({
      sources: [
        "how-speech-is-made/notes.md",
        "../src/aula_voice/data/phonevoice.py",
        "../docs/model.md",
      ],
    }),
    say`Take the word river. Each token has a window of frames.`,
    show`The brace, the arrow and the two rows leave. The token strip grows until six tokens fill the width: the tokens of the word river and the space after it, six violet boxes as wide as their windows, each with its own symbol inside.``40%`,
    say`But Kokoro is one token late. The window of a token holds the sound of the next token.`,
    show`Each symbol slides one box to the left, so each box now holds the symbol of the next token. The first symbol leaves at the left edge and a new symbol enters at the right edge.``50%`,
    say`aula voice measured this against a tracker's voicing.`,

    paragraph`In run 1 a pitch tracker, pYIN, measured the pitch labels on Kokoro's audio; against Kokoro's own pitch curve, pYIN has gaps and its last stretch ends before Kokoro's, and RMVPE jumps above it at its last frame and then stops.`({
      sources: [
        "how-speech-is-made/notes.md",
        "../docs/model.md",
        "../src/aula_voice/data/prosody.py",
        "../src/aula_voice/data/kokoro.py",
      ],
    }),
    say`Pitch comes from a tracker. In run 1, a tracker called pYIN measured it on Kokoro's audio.`,
    show`The six boxes leave. Out of the Kokoro box, Kokoro's wave grows as a green outline across the width. Under it a pitch plot opens, and a red curve, the labels of pYIN, draws in it with the name pYIN beside it.``40%`,
    say`Kokoro computes its own pitch curve inside. Here it is, in amber.`,
    show`In the same plot, behind the red curve, Kokoro's own pitch curve draws in amber, with the name Kokoro beside it.``40%`,
    say`The red curve has gaps. Its last stretch ends a tenth of a second before Kokoro's.`,
    say`RMVPE is another tracker. It jumps well above Kokoro's curve, then stops.`,
    show`Under the first plot, a copy of the amber curve grows into a second plot. A red curve, the labels of RMVPE, draws in it with the name RMVPE beside it: it follows the amber curve, has gaps in the middle, jumps above the amber curve at its last frame, and ends.``40%`,

    paragraph`A later run, run 4, learns from Kokoro's own pitch curve, an extra output that Kokoro computes inside, and uses no tracker.`({
      sources: ["how-speech-is-made/notes.md", "../docs/model.md", "../src/aula_voice/data/kokoro.py"],
    }),
    say`A later run, run 4, learns from that curve. It uses no tracker.`,
    show`The red curves and the second plot leave. The amber pitch curve stays, and an arrow carries it from the right end of the plot up into the student box.``40%`,

    paragraph`The pitch curves of run 1 (pYIN labels) and run 2 (RMVPE labels, a shorter training) have gaps where their labels stop, on their own timing; Kokoro's curve is not a clean truth either: it stays voiced to the end where the wave is almost flat and in consonants, so run 5 takes the voicing from the sounds.`({
      sources: [
        "how-speech-is-made/notes.md",
        "../docs/model.md",
        "../src/aula_voice/data/phonevoice.py",
      ],
    }),
    say`Here are run 1, which learned from pYIN, and run 2, a shorter training with RMVPE labels.`,
    show`The arrow leaves. The amber plot moves up under the wave and shrinks to the top of three pitch rows. All rows share one time axis, and each curve keeps its own timing.``40%`,
    say`Run 1 has gaps where its labels stop.`,
    show`In the second row, the pitch curve of run 1 draws in amber, with the name run 1 and pYIN beside it.``40%`,
    say`So does run 2.`,
    show`In the third row, the pitch curve of run 2 draws in amber, with the name run 2 and RMVPE beside it.``40%`,
    say`Kokoro's curve stays voiced to the end, where its wave is almost flat. It is voiced in consonants too. So run 5 takes the voicing from the sounds.`,
  ],
});
