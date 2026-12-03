import { defineChapter, say, show } from "@beff/aula";

import { paragraph } from "./kit.ts";

export default defineChapter({
  heading: "From text to sounds",
  metaphor: "a stack of tracks on one time line, built one track at a time.",
  rows: () => [
    paragraph`The video asks how a small model makes speech, and shows the object that it follows: five rows of one sentence on one time axis, from the tokens to the wave.`({
      sources: ["how-speech-is-made/notes.md", "../src/aula_voice/model.py"],
    }),
    say`How does a small model make speech?`,
    show`The stack of "main-plain" draws in from the left, five rows on one time axis, from top to bottom: the token strip, the pitch curve, the voicing bar, the energy curve and the wave, with no labels yet.``100%`,
    say`Here is one sentence, in five rows. All five rows share one time line.`,
    show`An arrow along the bottom of the stack, pointing right, is the time axis.``25%`,

    paragraph`The text becomes tokens: the sounds of the words, with stress marks, spaces and punctuation, from Kokoro's token table, and a pad at each end.`({
      sources: [
        "how-speech-is-made/notes.md",
        "../docs/model.md",
        "../src/aula_voice/text.py",
        "../src/aula_voice/model.py",
      ],
    }),
    say`Let us build it again, in order. First, the text.`,
    show`The five rows fade out, and the time axis stays. The sentence of the sample appears above the empty stack.``25%`,
    say`The model turns the text into tokens. A token is one sound, or a mark such as a stress mark or a space.`,
    show`The sentence fades into a strip of violet boxes, one for each token and all of the same width (schematic). Two boxes show their symbol. The label "tokens" appears at the left of the strip.``50%`,
    say`Each token comes from a fixed table, Kokoro's token table. A pad token marks each end.`,
    show`Two faint boxes fade in at the start and at the end of the strip. They are the pads.``25%`,

    paragraph`The model gives each token a length in frames. A frame is twelve and a half milliseconds, eighty in each second.`({
      sources: ["how-speech-is-made/notes.md", "../src/aula_voice/model.py"],
    }),
    say`Next, the model gives each token a length. Each length is a number of frames.`,
    show`The boxes stretch and shrink from the same width to their real lengths. The strip now fills the time axis, and the pad boxes keep their place at each end.``75%`,
    say`A frame is twelve and a half milliseconds. There are eighty frames in each second.`,
    show`A tick on the time axis marks the first second, with the label "1 s".``25%`,

    paragraph`For each frame the model makes three values, pitch, voicing and energy, and a head makes the wave from them. The next chapters take these steps in this order.`({
      sources: ["how-speech-is-made/notes.md", "../src/aula_voice/model.py"],
    }),
    say`For each frame, the model makes three values. The first is pitch.`,
    show`The amber pitch curve draws in from the left under the strip, with the label "pitch". It has gaps where no pitch is made.``75%`,
    say`The second is voicing.`,
    show`The teal voicing bar draws in under the pitch curve, with the label "voicing".``75%`,
    say`The third is energy.`,
    show`The blue energy curve draws in under the voicing bar, with the label "energy".``75%`,
    say`Last, a head turns these values into the wave.`,
    show`The green wave draws in at the bottom of the stack, with the label "wave". The full stack is on screen again.``100%`,
    say`The next chapters follow this chain in order. Durations, pitch, voicing, energy and the head. Then where the training comes from. Then how small and how steady the model is.`,
    say`In each chapter, we change one part, and we see what moves.`,
  ],
});
