import { defineProject } from "@beff/aula";

import { lexicon, theme } from "./kit.ts";
import fromTextToSounds from "./01-from-text-to-sounds.ts";
import durations from "./02-durations.ts";
import pitch from "./03-pitch.ts";
import voicing from "./04-voicing.ts";
import energy from "./05-energy.ts";
import inShort from "./09-in-short.ts";

export default defineProject({
  title: "How Speech Is Made",
  theme,
  lexicon,
  storyboard: `How the narrator of aula-voice (a small model, the "student") makes speech from text: it decides how long each sound lasts, then three curves for each frame (pitch, voicing and energy), then a head makes the wave. The video draws the real data of the current model (head convnext-src): the curves of short samples, each with one part changed. A chapter plays a sample with \`embed\` (aula#556) where its picture shows that sample's curves: the narration says which sample plays and never how it sounds. The files are in \`01-how-speech-is-made/samples/\`. Every claim comes from the current code and docs; each paragraph names its files in \`sources\`. Research history stays in the docs. \`01-how-speech-is-made/notes.md\` lists the claims and the numbers.

This is video 1 of four. Video 2 ("The Body") opens everything before the head: Expand, frame transformer A and frame transformer B. Video 3 ("The Head") draws the convnext-src head. Video 4 ("Learning and Shipping") covers the teacher, training, metrics and weight files.

Recurring objects (the kit draws each one, from \`curves.json\`):
- The token strip: a row of violet boxes, one for each token of the sentence, as wide as the length that the model gives it. A token is one sound, mark or space of the text, written in Kokoro's symbols. A box with a faint fill is a pad at the start or at the end. In chapter 1 the boxes start at equal width (schematic) and grow to their real lengths.
- The time axis: left to right. All plots of one sample share it. A frame is 12.5 milliseconds.
- The pitch curve: an amber line. Its height is the pitch on an axis in octaves (an octave is a double frequency). It is drawn only where the frame is voiced, so it has gaps (the model has a pitch value for every frame).
- The voicing bar: a teal bar in each stretch of voiced frames.
- The energy curve: a blue line. Its height is how loud each frame is.
- The wave: a green outline, mirrored around a middle line. Its height is the peak of the wave in each frame.
- An edit is drawn on the plain sample: the plain curve stays in grey, and the edited curve is on it in its own colour.
- The head: one grey box (structure). The three curves go into it from the left, and the wave comes out on the right. Chapter 1 shows the head as a labelled box. Video 2 opens the body before that box; video 3 opens the head itself.

Colours: amber is pitch, teal is voicing, blue is energy, green is the wave (what the head makes), violet is tokens and their lengths, grey is the plain sample and the structure, white is text.

Sizes: the curves are real data. The token widths and the time axis are real (80 frames in a second). The pitch axis is real, in octaves. The heights of the energy curve (a fixed axis, -4.2 to 1.6) and of the wave (the peak of each frame) are real values. Boxes of the head and arrows are schematic. Phoneme symbols are real IPA text (m.Text).`,
  chapters: [
    fromTextToSounds,
    durations,
    pitch,
    voicing,
    energy,
    inShort,
  ],
});