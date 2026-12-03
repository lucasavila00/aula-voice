import { defineChapter, say, show } from "@beff/aula";

import { paragraph } from "./kit.ts";

export default defineChapter({
  heading: "Energy",
  metaphor: "a loudness line that is pressed flat.",
  rows: () => [
    paragraph`The model gives each frame one number, its energy, and the energy is limited to a range.`({
      sources: ["how-speech-is-made/notes.md", "../src/aula_voice/model.py"],
    }),
    say`The third curve is energy: one number for each frame, how loud the frame is, on a log scale.`,
    show`Axes for one sample appear, with the time axis from the start of the sentence. The blue energy curve of the plain sample is drawn from left to right and keeps its place. The word energy labels it.``100%`,
    say`The model keeps it between minus four and a half, and three.`,

    paragraph`The energy curve and the peak of the wave mostly go up and down together, and both fall low at the end.`({
      sources: ["how-speech-is-made/notes.md", "how-speech-is-made/curves.json"],
    }),
    say`Under it is the wave, the sound that comes out.`,
    show`A thin baseline grows under the energy plot, on the same time axis. The green wave of the plain sample opens from it, left to right, mirrored around the baseline.``100%`,
    say`Its height is the peak of the wave in each frame. The two mostly go up and down together. At the end, the blue line falls low, and the green shape shrinks to a line.`,

    paragraph`One edit makes every voiced frame use one energy. The head makes a new wave from that curve, and the wave changes most where the energy changed most.`({
      sources: ["how-speech-is-made/notes.md", "../src/aula_voice/samples.py", "how-speech-is-made/curves.json"],
    }),
    say`Now one change. Take the voiced frames.`,
    show`A teal voicing bar grows from the left under the energy plot, one bar for each voiced stretch.``50%`,
    say`Give them all one energy, the median, the middle value. The other frames keep theirs.`,
    show`The blue energy curve turns grey and stays as the plain curve. A new blue curve forms from it: in each teal stretch it moves to one level, and everywhere else it follows the grey curve.``75%`,
    say`The head makes a new wave from the three curves, and this one is changed.`,
    show`The green wave turns grey. An arrow runs from the new blue curve down into a new row under the grey wave, and the wave of the edited sample opens in green from the end of the arrow, left to right, on the same time axis.``100%`,
    say`In the voiced frames, where the energy was above the median, the wave is mostly lower. Where it was below, the wave is mostly taller. The frames that are not voiced change much less.`,

    paragraph`The distance from the plain sample is larger for the flat energy edit than for the flat pitch and the voiced-everywhere edits, in this sentence.`({
      sources: ["how-speech-is-made/notes.md", "../src/aula_voice/samples.py", "how-speech-is-made/curves.json"],
    }),
    say`Here is the same measure as before: the distance from the plain sample, for three edits of this sentence. It compares spectrograms, not the sound itself.`,
    show`The plots leave. A baseline appears and three bars grow from it together: a blue bar for flat energy, an amber bar for flat pitch and a teal bar for all frames voiced, each as high as its distance and each with its number.``75%`,
    say`Flat energy has the largest of the three, zero point five seven. Flat pitch has zero point three seven, and all frames voiced has zero point zero eight.`,
  ],
});
