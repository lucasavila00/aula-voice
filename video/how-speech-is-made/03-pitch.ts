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
    paragraph`The model makes one pitch for each frame. The value is a log against two hundred hertz, so the curve is drawn on an axis in octaves, and it has gaps where the frame is not voiced.`({
      sources: [NOTES, MODEL, CONFIG],
    }),
    say`The model makes a pitch for each frame. Here is the pitch of one sentence.`,
    show`An empty plot with a faint baseline, the token strip of the plain sample under it with no symbols, and the pitch axis name at the left. The amber pitch curve of the plain sample draws from left to right, with a gap where a frame is not voiced.``100%`,
    say`The value is a log, against two hundred hertz. So we draw it in octaves. An octave is twice the frequency.`,
    show`Three faint horizontal rungs cross the plot, each with its number at the left: one hundred, two hundred and four hundred. Each rung is twice as high in frequency as the one below, and they are one equal step apart.``25%`,
    say`Where a frame is not voiced, the curve has a gap.`,

    paragraph`The code limits the pitch to a fixed range, and the head, the part that makes the wave, receives the curve.`({
      sources: [NOTES, MODEL],
    }),
    say`The code limits the log to a fixed range. Then the curve goes to the head, the part that makes the wave.`,
    show`The plot moves a little to the left. A green box for the head grows at the right, at the height of the curve, and an amber arrow runs from the end of the plot into it.``25%`,

    paragraph`A one-part change: the plain curve stays as the grey reference, and one edited copy shows what changes. A flat curve has one pitch. An octave is a fixed step on the octave axis, up or down.`({
      sources: [NOTES, SAMPLES],
    }),
    say`Now we change only this curve, on the same sentence. First, make it flat. Every voiced frame gets the mean pitch, one hundred eighty-four point seven hertz.`,
    show`The plain curve turns grey and stays. An amber copy of it, made from the same frames, flattens in place into one horizontal line at the mean pitch, with the same gaps. Its label, the number of the pitch, sits at the line.``25%`,
    say`Next, one octave up. Twelve semitones is one octave, and every voiced frame moves by the same distance.`,
    show`The flat line leaves. An amber copy of the grey curve slides up, whole, by exactly one rung. A short vertical arrow, as long as the space between two rungs, joins one frame of the grey curve to the same frame of the amber one.``25%`,
    say`One octave down is the same distance, the other way.`,
    show`The amber curve slides down, past the grey one, by one rung below it. The arrow turns to point down and is again as long as one rung.``25%`,

    paragraph`The same edit can touch only the end of a sentence. The last thirty-two voiced frames bend, and the curves end in three different ways.`({
      sources: [NOTES, SAMPLES],
    }),
    say`Now a shorter sentence. We change only its end: the last thirty-two voiced frames, four tenths of a second.`,
    show`The picture of the first sentence leaves, with its head. The plot of the second sentence takes its place on the same axis and at the same frame width, with its head nearer to the curve. The plain curve is amber, and a bracket under its last thirty-two voiced frames is marked with its length in seconds.``25%`,
    say`A fall of six semitones ends at seventy-seven hertz. The plain curve ends at one hundred nine.`,
    show`The plain curve turns grey. An amber copy of it bends down over the bracket, from the plain value to seventy-seven hertz at the last voiced frame. Before the bracket the two curves are the same.``25%`,
    say`A rise of eight semitones ends at one hundred seventy-three. The three curves end in three ways.`,
    show`A second amber copy bends up over the bracket to one hundred seventy-three hertz, and the first stays. The three ends are marked with their numbers.``25%`,

    paragraph`The pitch curve is a control: an edit changes this one curve and no other input of the head, and voicing and energy are two more curves like it.`({
      sources: [NOTES, MODEL],
    }),
    say`In each edit we changed one curve, and nothing else.`,
    say`Voicing and energy are two more curves like it.`,
    show`Two short lines, teal and blue and with no labels, grow from the left side of the head box and enter it below the amber arrow.``25%`,
    say`The head makes the wave from the curves it gets. So each curve is a control.`,
  ],
});
