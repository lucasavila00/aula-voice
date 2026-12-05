import { defineProject } from "@beff/aula";

import { lexicon, theme } from "./kit.ts";
import whyTheHeadChanged from "./01-why-the-head-changed.ts";
import theSource from "./02-the-source.ts";
import trunkAndWave from "./03-trunk-and-wave.ts";
import theChoice from "./04-the-choice.ts";
import inShort from "./05-in-short.ts";

export default defineProject({
  title: "The Head",
  theme,
  lexicon,
  storyboard: `How the narrator's head makes the wave in release v0.2.0 (run 6, arm 23, head convnext-src). Video 1 left the head as a grey box; this video opens it. Every claim comes from ADR-001, the arch doc of arm 23, docs/model.md and the code; each paragraph names its files in sources. 02-the-head/notes.md lists the claims and the numbers.

This is video 2 of three. Video 1 is the pipeline from tokens to wave. Video 3 covers the teacher, training, metrics and weight files.

Recurring objects (schematic; this video does not draw sample curves from curves.json):
- The plain head: a grey box of eight ConvNeXt blocks that invents magnitude and phase for each of 601 bins, then an inverse STFT. Runs 1 to 5 used this shape.
- Harmonic lines: thin amber (or grey) horizontals on a frequency axis. A red dashed break marks where the phase smear starts (about 2.5 to 3 kHz on the old runs).
- The source: stacked amber sines at F0 and its multiples, each with a fixed hashed start phase, cut off at 5 kHz.
- Source features: three violet/blue strips into the trunk (log magnitude, cos phase, sin phase) for 601 bins; bins above 5,040 Hz have no source.
- The trunk: embed (body B + pitch, voicing, energy), source_in, eight ConvNeXt blocks, out. Spectrum = magnitude × phase correction × source phasor + aperiodic × fixed phase table; then inverse STFT to the green wave.
- The choice: arm 23 flags as one selected path among rejected arms (schematic forks), then the release at 50,000 steps.

Colours: amber is pitch / F0 / the harmonic source; teal is voicing; blue is energy / magnitude; green is the wave; violet is phase / the aperiodic table; red is a fault or a broken harmonic; grey is structure; white is text.

Sizes: all drawings are schematic. Spoken numbers (601 bins, 5 kHz, 4,452,363 head parameters, band periodicity 0.273 vs 0.277 vs 0.299, parity 50 to 76 dB) come from notes.md and the cited docs.`,
  chapters: [whyTheHeadChanged, theSource, trunkAndWave, theChoice, inShort],
});
