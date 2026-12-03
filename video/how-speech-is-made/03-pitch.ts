import { defineChapter, say, show } from "@beff/aula";

import { paragraph } from "./kit.ts";

const NOTES = "how-speech-is-made/notes.md";
const MODEL = "../src/aula_voice/model.py";
const CONFIG = "../src/aula_voice/config.py";
const SAMPLES = "../src/aula_voice/samples.py";

export default defineChapter({
  heading: "Pitch",
  metaphor:
    "a ladder of octaves: the pitch curve is a line on a ladder, and each rung is twice as high as the one below it.",
  rows: () => [
    paragraph`The model makes one pitch for each frame. It gives the value as a logarithm of the frequency, compared with two hundred hertz, so the curve is drawn on an axis in octaves, and only where the frame is voiced.`({
      sources: [NOTES, MODEL, CONFIG],
    }),
    say`The model makes a pitch for each frame. Here is the pitch of one sentence.`,
    show`An empty plot with a faint baseline, the token strip of the plain sample under it with no symbols, and the pitch axis name at the left. The amber pitch curve of the plain sample draws from left to right, with gaps.``100%`,
    say`The model gives the pitch as a logarithm of the frequency, compared with two hundred hertz. We draw it in octaves: one octave is a doubling.`,
    show`Three faint horizontal rungs cross the plot, each with its number at the left: one hundred, two hundred and four hundred. Each rung is twice as high in frequency as the one below, and they are one equal step apart.``25%`,
    say`We draw the curve only where the frame is voiced, as in a vowel.`,

    paragraph`A one-part change: the plain curve stays as the grey reference, and one edited copy shows what changes. A flat curve has one pitch. An octave is a fixed step on the octave axis, up or down.`({
      sources: [NOTES, SAMPLES],
    }),
    say`Now we change only this curve, on the same sentence. First, make it flat. Every voiced frame gets the mean pitch, one hundred eighty-four point seven hertz.`,
    show`The plain curve turns grey and stays. An amber copy of it, made from the same frames, flattens in place into one horizontal line at the mean pitch of the voiced frames, with the same gaps. The text 184.7 Hz sits at the line.``25%`,
    say`Next, one octave up. Twelve semitones is one octave, and every voiced frame moves by the same distance.`,
    show`The flat line and its text leave. An amber copy of the grey curve slides up, whole, by exactly one rung. A short vertical arrow, as long as the space between two rungs, joins one frame of the grey curve to the same frame of the amber one.``25%`,
    say`One octave down is the same distance, the other way.`,
    show`The amber curve slides down, past the grey one, by one rung below it. The arrow turns to point down and is again as long as one rung.``25%`,

    paragraph`The same edit can touch only the end of a sentence. The pitch of the last thirty-two voiced frames bends in a straight line, and the curves end in three different ways.`({
      sources: [NOTES, SAMPLES],
    }),
    say`Now a shorter sentence. We change only its end: the last thirty-two voiced frames, four tenths of a second of voice.`,
    show`The picture of the first sentence leaves. The plot of the second sentence takes its place on the same axis and at the same frame width, with the rungs and the token strip. The plain curve is amber. A bracket under it covers the last thirty-two voiced frames, from the first of them to the last (frames 47 to 110, found from the data), so it also covers the gaps between them. Its text is 32 frames.``25%`,
    say`A fall of six semitones ends at seventy-seven hertz. The plain curve ends at one hundred nine.`,
    show`The plain curve turns grey. An amber copy of it bends down in a straight line over the voiced frames of the bracket, from the plain value to the text 77 Hz at its last voiced frame. The text 109 Hz sits at the end of the grey curve. Before the bracket the two curves are the same.``25%`,
    say`A rise of eight semitones ends at one hundred seventy-three.`,
    show`A second amber copy bends up in the same way over the voiced frames of the bracket, to the text 173 Hz at its last voiced frame, and the first copy stays.``25%`,

    paragraph`The head receives three curves, and each edit changes one of them.`({
      sources: [NOTES, MODEL],
    }),
    say`The head is the part that makes the wave. It gets three curves: pitch, voicing and energy.`,
    show`The fall and the rise copies, their texts and the bracket leave. Under the amber pitch curve of the same sample, a teal voicing bar and a blue energy curve grow on the same time axis, each with its name: voicing and energy.``25%`,
    say`In each edit we changed one of them, and nothing else.`,
  ],
});
