import { defineProject } from "@beff/aula";

import { lexicon, theme } from "./kit.ts";
import fromTextToSounds from "./01-from-text-to-sounds.ts";
import durations from "./02-durations.ts";
import pitch from "./03-pitch.ts";
import voicing from "./04-voicing.ts";
import energy from "./05-energy.ts";
import theHead from "./06-the-head.ts";
import theTeacher from "./07-the-teacher.ts";
import smallAndTheSameEachTime from "./08-small-and-the-same-each-time.ts";
import inShort from "./09-in-short.ts";

export default defineProject({
  title: "How Speech Is Made",
  theme,
  lexicon,
  storyboard: `How the narrator of aula-voice (a small model, the "student") makes speech from text: it decides how long each sound lasts, then three curves for each frame (pitch, voicing and energy), then a head makes the wave. The video draws the real data of the model, run 1 at 300,000 steps (release v0.1.3): the curves of short samples, each with one part changed. The chapters have no audio: aula chapters cannot embed audio yet (aula#514), so a picture shows the curves, not the sound. Every claim comes from a file of this repository; each paragraph names its files in \`sources\`. \`how-speech-is-made/notes.md\` lists the claims and the numbers.

Recurring objects (the kit draws each one, from \`curves.json\`):
- The token strip: a row of violet boxes, one for each token of the sentence, as wide as the length that the model gives it. A token is one sound, mark or space of the text, written in Kokoro's symbols. A box with a faint fill is a pad at the start or at the end. In chapter 1 the boxes start at equal width (schematic) and grow to their real lengths.
- The time axis: left to right. All plots of one sample share it. A frame is 12.5 milliseconds.
- The pitch curve: an amber line. Its height is the pitch on an axis in octaves (an octave is a double frequency). It is drawn only where the frame is voiced, so it has gaps (the model has a pitch value for every frame).
- The voicing bar: a teal bar in each stretch of voiced frames.
- The energy curve: a blue line. Its height is how loud each frame is.
- The wave: a green outline, mirrored around a middle line. Its height is the peak of the wave in each frame.
- An edit is drawn on the plain sample: the plain curve stays in grey, and the edited curve is on it in its own colour.
- The head: one grey box (structure). The three curves go into it from the left, and the wave comes out on the right. Chapter 1 shows the head as a labelled box; chapter 6 draws it inside. In chapter 6 a schematic sine and schematic pieces of wave show how the wave is built (they are not data; the chapter says so by their form: thin, dashed or faint).
- The teacher: Kokoro's own pitch is an amber line. The pitch trackers' labels are red lines. They differ from Kokoro's own curve in places (a difference, not a proven error).

Colours: amber is pitch, teal is voicing, blue is energy, green is the wave (what the head makes), violet is tokens and their lengths, red is a pitch tracker's label, grey is the plain sample and the structure, white is text.

Sizes: the curves are real data. The token widths and the time axis are real (80 frames in a second). The pitch axis is real, in octaves. The heights of the energy curve (a fixed axis, -4.2 to 1.6) and of the wave (the peak of each frame) are real values. Boxes of the head, arrows, the sine and the pieces of wave are schematic. Phoneme symbols are written as real IPA text (m.Text). Until the aula fix for aula#551 is built into this project, some of them (ɛ ʃ ɹ ɒ ɡ ː θ ɑ ɪ) draw as empty boxes in previews: leave them as they are, as placeholders, and do not draw a symbol with a workaround (no shapes, no letters in its place). The video will be re-rendered with the fixed aula build. Chapter 8 draws sizes as grey bars to scale (parameters, then bytes) and the model as one grey box.`,
  chapters: [
    fromTextToSounds,
    durations,
    pitch,
    voicing,
    energy,
    theHead,
    theTeacher,
    smallAndTheSameEachTime,
    inShort,
  ],
});
