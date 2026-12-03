import { defineChapter, pronounce, say, show } from "@beff/aula";

import { paragraph } from "./kit.ts";

export default defineChapter({
  heading: "The teacher",
  metaphor: "a student who learns from a teacher, with a note-taker between them whose notes can differ from the teacher's work.",
  rows: () => [
    paragraph`Each training of the student is a run; the student of this video is run 1, at 300,000 training steps. In run 1 the student learns from another model, Kokoro: from its audio and a duration for each token, and it learns the pitch, voicing and energy of that audio.`({
      sources: [
        "how-speech-is-made/notes.md",
        "../docs/model.md",
        "../README.md",
        "../src/aula_voice/data/kokoro.py",
        "../src/aula_voice/samples.py",
      ],
    }),
    say`The student learns from a teacher, not from people: a model called Kokoro. Its voice is ${pronounce("bf_emma", { say: "B F Emma" })}, and its license is Apache two point oh.`,
    show`Below the heading, at the top, two boxes appear with a wide gap between them: the box Kokoro v1.0 on the left, with bf_emma and Apache-2.0 under it, and the box student on the right. Texts on screen: 4.``25%`,
    say`Each training is a run. This video shows run 1, at three hundred thousand training steps.`,
    show`The name run 1 appears under the student box. Texts on screen: 5.``25%`,
    say`Kokoro gives it audio, and a duration for each token. For one sentence: We walked along the river until it got dark.`,
    show`Two rows come out of the Kokoro box and fill the width below it, each with a short name at its left: Kokoro's wave as a green outline, named audio, and Kokoro's token strip as violet boxes with no symbols in them, named durations. Both are real data of the sentence. Texts on screen: 7.``40%`,
    say`The student learns to copy both, and the pitch, voicing and energy of the audio.`,
    show`A brace closes the two rows at their right end. An arrow goes from the brace up into the student box. Texts on screen: 7.``40%`,

    paragraph`Kokoro's duration windows are one token late: the window of a token holds the sound of the next token. aula voice measured this against the voicing of RMVPE, a pitch tracker.`({
      sources: [
        "how-speech-is-made/notes.md",
        "../src/aula_voice/data/phonevoice.py",
        "../docs/model.md",
      ],
    }),
    say`Take the word got. Each token has a window of frames.`,
    show`The brace, the arrow, the wave row, the two row names and the two small labels under the Kokoro box leave. The token strip stays: it is Kokoro's whole strip of 49 boxes, 222 frames, with no symbols. It zooms in on frames 120 to 138, the tokens of got and its two spaces; the other 44 boxes slide off the left and right edges of the screen, and the five boxes keep the strip's height and fill the width, as wide as their windows. Build detail: tokenStrip places boxes by token.start, so a five-box strip built alone takes the five tokens with starts shifted by -120 and total = 18, and replaces the whole strip. Each box has the symbol of its token inside, as the kit's token strip draws it: a dot for a space, ɡ, ɒ, t and a dot for a space. The symbols are real IPA text; they draw with the aula build that has the fix of #551. Texts on screen: 8.``40%`,
    say`But aula voice measured that Kokoro is one token late: each window holds the sound of the next token.`,
    show`Each symbol slides one box to the left, so each box now holds the symbol of the next token. The first dot leaves at the left edge and the symbol d enters at the right edge. Texts on screen: 8.``50%`,

    paragraph`In run 1 a pitch tracker, pYIN, measured a pitch curve on Kokoro's audio; against Kokoro's own pitch curve, pYIN has gaps and its last stretch ends before Kokoro's, and RMVPE, the tracker of run 2, jumps above it at its last frame and then stops; run 4 learns from Kokoro's own curve and uses no tracker.`({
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
    show`The five boxes and their symbols leave. Out of the Kokoro box, Kokoro's wave grows as a green outline across the width, named audio. Under it a pitch plot opens with its axis name pitch, and a red curve, the curve that pYIN measured, draws in it with the name pYIN beside it. Texts on screen: 6.``40%`,
    say`Here is Kokoro's own pitch curve, in amber.`,
    show`In the same plot, behind the red curve, Kokoro's own pitch curve draws in amber, with the name Kokoro beside it. Texts on screen: 7.``40%`,
    say`The red curve has gaps. Its last stretch ends a tenth of a second before Kokoro's.`,
    say`RMVPE is another tracker. It jumps above Kokoro's curve, then stops.`,
    show`Under the first plot, a copy of the amber curve grows into a second plot. A red curve, the curve that RMVPE measured, draws in it with the name RMVPE beside it: it follows the amber curve, has gaps in the middle, jumps above the amber curve at its last frame, and ends. Texts on screen: 8.``40%`,
    say`Run 4 learns from Kokoro's own curve instead. No tracker.`,
    show`The red curves, the second plot and their names leave. The amber pitch curve stays, and an arrow carries it from the right end of the plot up into the student box, in the right-hand gutter, so it does not cross the wave row. As the arrow arrives, the name under the student box changes from run 1 to run 4. Texts on screen: 6.``40%`,

    paragraph`The pitch curves of run 1 (pYIN) and of run 2 (RMVPE) have gaps too, where their voicing is off; Kokoro's own curve goes on to frame 160, where the wave is almost flat; run 5 keeps Kokoro's pitch and takes the voicing from the sounds of the tokens.`({
      sources: [
        "how-speech-is-made/notes.md",
        "../docs/model.md",
        "../src/aula_voice/data/phonevoice.py",
        "../src/aula_voice/listen.py",
      ],
    }),
    say`Here are run 1, from pYIN, and run 2, from RMVPE.`,
    show`The arrow, the student box with run 4, and the Kokoro box leave. The amber plot stays under the wave, where the Kokoro box left free space, and shrinks to the top of three pitch rows; rows 2 and 3 grow from baseline() rules under it. All rows and the wave share one time axis of 227 frames, so a frame has the same width everywhere, and each curve keeps its own timing. Texts on screen: 3.``40%`,
    say`Run 1 has gaps too, where its voicing is off.`,
    show`In the second row, the pitch curve of run 1 draws in amber, with the name run 1 and pYIN beside it. Texts on screen: 5.``40%`,
    say`So does run 2.`,
    show`In the third row, the pitch curve of run 2 draws in amber, with the name run 2 and RMVPE beside it. Run 2 is a local checkpoint of 100,000 steps, not a release; run 1 is 300,000 steps (not drawn). Texts on screen: 7. For the picture step: the last frames of Kokoro's curve, 154 to 160 (about 3% of the width, where the wave peak is 0.03 or less), get a thin tint behind the amber curve and the wave, with no text.``40%`,
    say`Kokoro's own curve goes on to the end of the sentence, where its wave is almost flat. Run 5 keeps Kokoro's pitch, and takes the voicing from the sounds of the tokens instead.`,
  ],
});
