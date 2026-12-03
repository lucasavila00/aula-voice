import { defineChapter, say, show } from "@beff/aula";

import { paragraph } from "./kit.ts";

export default defineChapter({
  heading: "Voicing",
  metaphor: "a switch under each frame: the pitch line is drawn only where the switch is on.",
  rows: () => [
    paragraph`Voicing is a yes or no for each frame, and the pitch curve is drawn only on the voiced frames, though the model has a pitch value for every frame.`({
      sources: [
        "how-speech-is-made/notes.md",
        "how-speech-is-made/curves.json",
        "../src/aula_voice/model.py",
        "../src/aula_voice/samples.py",
      ],
    }),
    say`Here is the pitch curve of one sentence, as the model makes it: the plain sample.`,
    show`The amber pitch curve of the plain sample draws from left to right on its octave axis, in a box with a faint baseline row under it. It is in nine pieces, one of them a single frame, with gaps between them.``50%`,
    say`It has gaps. They come from voicing, a yes or no for each frame.`,
    show`In the row under the curve, a teal bar grows in each stretch of voiced frames, left to right. Each bar sits under one piece of the amber curve, and each gap of the curve sits over an empty stretch of the row.``25%`,
    say`The curve is drawn only on the yes frames, the voiced ones. The model has a pitch for every frame.`,

    paragraph`The model makes a voiced score for each frame, a rule raises the score of every vowel frame, and hard_prosody turns each score into one if it is above zero, and zero if not.`({
      sources: ["../src/aula_voice/model.py", "../src/aula_voice/config.py", "how-speech-is-made/notes.md"],
    }),
    say`The model makes a voiced score for each frame.`,
    say`A rule raises the score of every vowel frame, so a vowel is always voiced. This checkpoint has this rule. Then each score becomes one if it is above zero, and zero if not.`,
    show`Under the teal bar, the violet boxes of the vowel tokens of the sentence fade in at their real lengths. Each box lies fully under a teal bar.``25%`,

    paragraph`The head gets the voicing as zero or one, so one edit can set it for every frame.`({
      sources: ["../src/aula_voice/model.py", "../docs/model.md", "how-speech-is-made/curves.json", "how-speech-is-made/notes.md"],
    }),
    say`The head gets this zero or one, with the pitch and the energy. Set every frame to voiced.`,
    show`The vowel boxes leave. The plain pitch curve turns grey and the plain teal bar turns grey, as the reference. A new teal bar fills the whole row from left to right.``50%`,
    say`The pitch curve is now drawn on every frame.`,
    show`A new amber curve draws over the grey one, from left to right. It follows the grey curve where that exists and also crosses its gaps, over the whole axis.``50%`,
    say`Now set every frame to unvoiced, vowels too. The bar and the curve are gone.`,
    show`The teal bar and the amber curve shrink away, and only the grey plain curve and the grey plain bar stay on the axes.``50%`,

    paragraph`In this sentence, both voicing edits change the result less than a flat pitch does.`({
      sources: [
        "how-speech-is-made/notes.md",
        "how-speech-is-made/curves.json",
        "../src/aula_voice/samples.py",
        "../src/aula_voice/config.py",
      ],
    }),
    say`To compare two samples, we use the mel distance. In each frame, we measure how loud the sound is in each band of frequencies, on a log scale. The mel distance is the average size of the gap to the plain sample.`,
    show`The grey plain curve and the grey plain bar shrink into one small grey mark at zero on a new horizontal axis, named mel distance. The axis grows to the right from the mark, with three empty rows for three bars: all voiced, none voiced, flat pitch.``50%`,
    say`All voiced is zero point zero eight.`,
    show`A short teal bar grows from zero in the first row, to the real length of 0.08, and its name and its value are at its end.``50%`,
    say`None voiced is zero point two three.`,
    show`A longer teal bar grows in the second row, to 0.23, on the same scale, with its name and its value at its end.``50%`,
    say`A flat pitch, the edit of the last chapter, is zero point three seven.`,
    show`A longer amber bar grows in the third row, to 0.37, with its name and its value at its end. It is longer than both teal bars.``50%`,
    say`In this sentence, voicing changes the result less than a flat pitch does. This is measured on this checkpoint, not a claim about voicing.`,
  ],
});
