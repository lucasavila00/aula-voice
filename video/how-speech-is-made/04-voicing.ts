import { defineChapter, say, show } from "@beff/aula";

import { paragraph } from "./kit.ts";

export default defineChapter({
  heading: "Voicing",
  metaphor: "a switch under each frame: the pitch line is drawn only where the switch is on.",
  rows: () => [
    paragraph`A frame is voiced or it is not, and only a voiced frame has a pitch.`({
      sources: ["how-speech-is-made/notes.md", "how-speech-is-made/curves.json", "../src/aula_voice/model.py"],
    }),
    say`Here is the pitch curve of one sentence.`,
    show`The amber pitch curve of the plain sample draws from left to right on its octave axis, in a box with a faint baseline row under it. It is in several pieces, with gaps between them.``50%`,
    say`It has gaps. A frame in a gap has no pitch.`,
    say`That is voicing. A frame is voiced when the vocal folds vibrate, as in a vowel, an m or a z. In s, in t and in silence, they do not. So only a voiced frame has a pitch.`,
    show`In the row under the curve, a teal bar grows in each stretch of voiced frames, left to right. Each bar sits under one piece of the amber curve, and each gap of the curve sits over an empty stretch of the row.``50%`,

    paragraph`The model makes a voiced score for each frame, hard_prosody turns it into zero or one, and a rule keeps every vowel voiced.`({
      sources: ["../src/aula_voice/model.py", "../src/aula_voice/config.py", "how-speech-is-made/notes.md"],
    }),
    say`The model makes a voiced score for each frame. The function hard prosody turns the score into zero or one.`,
    say`One more rule: every frame of a vowel is voiced. Run one has this rule on.`,
    show`Under the teal bar, the violet boxes of the vowel tokens of the sentence fade in at their real lengths. Each box lies fully under a teal bar.``50%`,

    paragraph`The head gets the voicing as zero or one, so one edit can set it for every frame.`({
      sources: ["../src/aula_voice/model.py", "../docs/model.md", "how-speech-is-made/curves.json"],
    }),
    say`The head gets this zero or one, with the pitch and the energy. Set every frame to voiced.`,
    show`The vowel boxes leave. The plain pitch curve turns grey and the plain teal bar turns grey, as the reference. A new teal bar fills the whole row from left to right.``50%`,
    say`The pitch curve now runs through every frame.`,
    show`A new amber curve draws over the grey one, from left to right. It follows the grey curve where that exists and also crosses its gaps, over the whole axis.``50%`,
    say`Now set no frame to voiced. The bar and the curve are gone.`,
    show`The teal bar and the amber curve shrink away, and only the grey plain curve and the grey plain bar stay on the axes.``50%`,

    paragraph`The mel distance from the plain sample is small for both edits, and smaller than for a flat pitch, so this head hardly uses the voicing.`({
      sources: ["how-speech-is-made/notes.md", "how-speech-is-made/curves.json", "../src/aula_voice/samples.py"],
    }),
    say`Now measure the change. The mel distance is the average difference between the mel spectrograms of two clips. A mel spectrogram shows the energy at each frequency over time.`,
    show`The axes leave. A horizontal axis starts at zero on the left of a new plot, with three empty rows for three bars.``25%`,
    say`With all frames voiced, it is zero point zero eight.`,
    show`A short teal bar grows from zero in the first row, to the real length of 0.08.``50%`,
    say`With no frame voiced, it is zero point two three.`,
    show`A longer teal bar grows in the second row, to 0.23, on the same scale.``50%`,
    say`A flat pitch, for comparison, is zero point three seven.`,
    show`A longer amber bar grows in the third row, to 0.37. It is longer than both teal bars.``50%`,
    say`So in run one, the head hardly uses the voicing. This is a result of this checkpoint, not a claim about voicing. The sample with no voiced frame is not a whisper.`,
  ],
});
