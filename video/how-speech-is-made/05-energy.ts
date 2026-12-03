import { defineChapter, say, show } from "@beff/aula";

import { paragraph } from "./kit.ts";

export default defineChapter({
  heading: "Energy",
  metaphor: "a loudness line that is pressed flat.",
  rows: () => [
    paragraph`The model gives each frame one number, its energy, and the energy is limited to a range.`({
      sources: ["how-speech-is-made/notes.md", "../src/aula_voice/model.py"],
    }),
    say`The third curve is energy.`,
    show`Axes for one sample appear, with the time axis from the start of the sentence. The blue energy curve of the plain sample is drawn from left to right and keeps its place. The word energy labels it.``100%`,
    say`Each frame has one number, a normalised log energy. It says how loud the frame is. The model keeps it between minus four and a half, and three.`,

    paragraph`The energy curve and the peak of the wave go up and down together, and both fall to nothing at the end.`({
      sources: ["how-speech-is-made/notes.md", "how-speech-is-made/curves.json"],
    }),
    say`Under it is the wave, the sound that comes out.`,
    show`Under the energy curve and on the same time axis, the green wave of the plain sample grows from left to right, mirrored around a middle line.``100%`,
    say`Its height is the peak of the wave in each frame. The two go up and down together. At the end, the blue line falls, and the green shape shrinks to a line.`,

    paragraph`One edit makes every voiced frame use one energy, and the wave changes where the energy changed.`({
      sources: ["how-speech-is-made/notes.md", "../src/aula_voice/samples.py", "how-speech-is-made/curves.json"],
    }),
    say`Now one change. Take the voiced frames.`,
    show`A teal voicing bar grows from the left under the energy plot, one bar for each voiced stretch.``50%`,
    say`Give them all one energy, the median, the middle value. The other frames keep theirs.`,
    show`The blue energy curve turns grey and stays as the plain curve. A new blue curve forms from it: in each teal stretch it moves to one level, and everywhere else it follows the grey curve.``75%`,
    say`Now the wave of the edited sample.`,
    show`The green wave turns grey. The wave of the edited sample grows in green in a row under it, on the same time axis.``100%`,
    say`In the voiced frames, the tallest parts are lower, and the thinnest parts are taller. The frames that are not voiced change much less.`,

    paragraph`The distance between spectrograms measures how far an edit moves the result, and the energy edit moves it the most.`({
      sources: ["how-speech-is-made/notes.md", "../src/aula_voice/samples.py", "how-speech-is-made/curves.json"],
    }),
    say`One number measures the change: a distance between spectrograms. A spectrogram is a picture of the sound's frequencies over time. The number measures the spectrograms, not the sound.`,
    say`For flat energy it is zero point five seven.`,
    show`The plots leave. A baseline appears and a blue bar grows from it to the height of the distance of the flat energy sample, with its number.``75%`,
    say`Flat pitch gives zero point three seven, and all frames voiced gives zero point zero eight. Flat energy is larger than any pitch or voicing edit.`,
    show`Next to the blue bar, an amber bar grows for the flat pitch sample and a teal bar for the voiced everywhere sample, each with its number and each as high as its distance.``50%`,
  ],
});
