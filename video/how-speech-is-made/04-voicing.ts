import { defineChapter, say, show } from "@beff/aula";

import { paragraph } from "./kit.ts";

export default defineChapter({
  heading: "Voicing",
  metaphor: "a switch under each frame: the pitch line is drawn only where the switch is on.",
  rows: () => [
    paragraph`Each frame is voiced or unvoiced, and the pitch curve is drawn only on voiced frames, though the model has a pitch value for every frame.`({
      sources: [
        "how-speech-is-made/notes.md",
        "how-speech-is-made/curves.json",
        "../src/aula_voice/model.py",
        "../src/aula_voice/samples.py",
        "../docs/model.md",
        "../src/aula_voice/data/phonevoice.py",
      ],
    }),
    say`Here is the pitch curve of one sentence.`,
    show`The amber pitch curve of the plain sample draws from left to right on its octave axis, in a box with a faint baseline row under it. It is in nine pieces, one of them a single frame, with gaps between them.``50%`,
    say`It has gaps. They come from voicing: each frame is voiced or not.`,
    show`In the row under the curve, a teal bar grows in each stretch of voiced frames, left to right. Each bar sits under one piece of the amber curve, and each gap of the curve sits over an empty stretch of the row.``25%`,
    say`The curve is drawn only where a frame is voiced. The model has a pitch for every frame.`,
    say`In the labels of a later run, vowels are voiced. P, t, k, f and s are not.`,

    paragraph`The model makes a voiced score for each frame, a rule raises the score of every vowel frame, and hard_prosody turns each score into zero or one.`({
      sources: ["../src/aula_voice/model.py", "../src/aula_voice/config.py", "how-speech-is-made/notes.md"],
    }),
    say`The model makes a voiced score for each frame.`,
    say`A rule raises the score of every vowel frame, so every vowel is voiced. Run one, trained for three hundred thousand steps, has this rule.`,
    show`Under the teal bar, the violet boxes of the vowel tokens of the sentence fade in at their real lengths. Each box lies fully under a teal bar.``50%`,
    say`Then hard prosody turns each score into zero or one.`,

    paragraph`The head gets the voicing as zero or one, so one edit can set it for every frame.`({
      sources: ["../src/aula_voice/model.py", "../docs/model.md", "how-speech-is-made/curves.json", "how-speech-is-made/notes.md"],
    }),
    say`The head gets this zero or one, with the pitch and the energy. Set every frame to voiced.`,
    show`The vowel boxes leave. The plain pitch curve turns grey and the plain teal bar turns grey, as the reference. A new teal bar fills the whole row from left to right.``50%`,
    say`The pitch curve is now drawn on every frame.`,
    show`A new amber curve draws over the grey one, from left to right. It follows the grey curve where that exists and also crosses its gaps, over the whole axis.``50%`,
    say`Now set every frame to unvoiced, vowels too. The bar and the curve are gone.`,
    show`The teal bar and the amber curve shrink away, and only the grey plain curve and the grey plain bar stay on the axes.``50%`,

    paragraph`In this sentence, both voicing edits change the mel spectrogram less than a flat pitch does, so this head hardly uses the voicing.`({
      sources: [
        "how-speech-is-made/notes.md",
        "how-speech-is-made/curves.json",
        "../src/aula_voice/samples.py",
      ],
    }),
    say`To compare, we use the mel distance: the average difference between the log mel spectrograms of a sample and the plain sample.`,
    show`The grey plain curve and the grey plain bar shrink into one small grey mark at zero on a new horizontal axis, named mel distance. The axis grows to the right from the mark, with three empty rows for three bars: all voiced, none voiced, flat pitch.``50%`,
    say`All voiced is zero point zero eight.`,
    show`A short teal bar grows from zero in the first row, to the real length of 0.08, and its name and its value are at its end.``50%`,
    say`None voiced is zero point two three.`,
    show`A longer teal bar grows in the second row, to 0.23, on the same scale, with its name and its value at its end.``50%`,
    say`A flat pitch, the mean on all voiced frames, is zero point three seven.`,
    show`A longer amber bar grows in the third row, to 0.37, with its name and its value at its end. It is longer than both teal bars.``50%`,
    say`In this sentence, voicing changes the mel spectrogram less than a flat pitch does. So in run one, the head hardly uses the voicing. This is a result of this checkpoint, not a claim about voicing.`,
  ],
});
