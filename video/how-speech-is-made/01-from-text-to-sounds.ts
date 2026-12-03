import { defineChapter, say, show } from "@beff/aula";

import { paragraph } from "./kit.ts";

export default defineChapter({
  heading: "From text to sounds",
  metaphor: "a stack of rows on one time axis, built one row at a time.",
  rows: () => [
    paragraph`The video asks how a small model makes speech. This model is a narrator for aula videos. The video follows one sentence, as five rows on one time axis, from the tokens to the wave.`({
      sources: ["how-speech-is-made/notes.md", "../README.md", "../src/aula_voice/model.py"],
    }),
    say`How does a small model make speech?`,
    show`The stack of "main-plain" draws in from the left, five rows on one time axis, from top to bottom: the token strip, the pitch curve, the voicing bar, the energy curve and the wave, with no labels yet.``100%`,
    say`This small model is a narrator for aula videos. Here is one sentence that it makes, in five rows.`,
    say`All five rows share one time axis.`,
    show`An arrow along the bottom of the stack, pointing right, is the time axis. It has the label "time" at its end.``25%`,

    paragraph`The text becomes tokens before the model starts. The front end is the one of Kokoro, a larger model: it turns the words into sounds, and gives each sound a token from its table, with a pad at each end.`({
      sources: [
        "how-speech-is-made/notes.md",
        "../README.md",
        "../docs/model.md",
        "../src/aula_voice/text.py",
        "../src/aula_voice/model.py",
      ],
    }),
    say`Let us build it again, in order. First, the text.`,
    show`The five rows fade out, and the time axis stays. The sentence of the sample appears in three pieces of three words, above the empty stack.``25%`,
    say`The text becomes tokens before the model starts. The front end is the one of Kokoro, a larger model. It turns the words into sounds, and gives each sound a token.`,
    show`The three pieces of the sentence change into the sound symbols of their words, and these fade into a strip of violet boxes: one box for each token, all of the same width, with a dashed outline (schematic). Two boxes keep their symbol, ɛ and l. The label "tokens" appears at the left of the strip.``50%`,
    say`There is one token for each sound, mark or space. A pad token marks each end.`,
    show`Two faint boxes fade in at the start and at the end of the strip. They are the pads.``25%`,

    paragraph`The model gives each token a length in frames. A frame is twelve and a half milliseconds, eighty in each second.`({
      sources: ["how-speech-is-made/notes.md", "../src/aula_voice/model.py", "../src/aula_voice/config.py"],
    }),
    say`Now the model starts. It gives each token a length. Each length is a number of frames.`,
    show`The boxes stretch and shrink from the same width to their real lengths, and their outline turns solid. The strip now fills the time axis, and the pad boxes keep their place at each end.``75%`,
    say`A frame is twelve and a half milliseconds. There are eighty frames in each second.`,
    show`Two ticks on the time axis mark the first second, with the label "1 s". The label "time" fades out.``25%`,

    paragraph`For each frame the model makes three values, pitch, voicing and energy, and a head makes the wave from them and from the sounds of each frame.`({
      sources: ["how-speech-is-made/notes.md", "../src/aula_voice/model.py", "../src/aula_voice/config.py"],
    }),
    say`For each frame, the model makes three values. The first is pitch, how high the voice is. We draw it only where the frame is voiced: where the voice is on, as in a vowel.`,
    show`The two symbols fade out. The amber pitch curve draws in from the left under the strip, with the label "pitch". It has gaps where the frame is not voiced.``75%`,
    say`The second is voicing: it says which frames are voiced.`,
    show`The teal voicing bar draws in under the pitch curve, with the label "voicing".``75%`,
    say`The third is energy, how loud the frame is.`,
    show`The blue energy curve draws in under the voicing bar, with the label "energy".``75%`,
    say`Last, a head takes these three values, and the sounds of each frame, and makes the wave, the sound itself.`,
    show`A grey box with the label "head" appears at the left of the bottom row. Three thin arrows, amber, teal and blue, run from the three curves into it, and a fourth thin dashed grey arrow runs from the token strip into it (schematic: the head really gets the state of frame transformer B). Then the green wave draws out of it, with the label "wave". The full stack is on screen again.``100%`,
    say`The next chapters take this chain one step at a time.`,
    say`In each of the next four chapters, we change one part of a sample, and we see what moves.`,
  ],
});
