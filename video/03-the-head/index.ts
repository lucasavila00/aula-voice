import { defineProject } from "@beff/aula";

import { lexicon, theme } from "./kit.ts";
import intoTheHead from "./01-into-the-head.ts";
import theSource from "./02-the-source.ts";
import trunkAndWave from "./03-trunk-and-wave.ts";
import whyThisMachine from "./04-in-short.ts";

export default defineProject({
  title: "The Head",
  theme,
  lexicon,
  storyboard: `How the narrator's head works as one concrete machine, as the code is now (\`convnext-src\` in \`src/aula_voice/model.py\` and the exported student config). Video 1 left the head as a grey box; video 2 opened the body that feeds it; this video opens the head with real rates and shapes. No research history, arms, runs or release talk — that stays in the docs. \`03-the-head/notes.md\` lists the numbers.

This is video 3 of four. Video 1 is the pipeline from tokens to wave. Video 2 ("The Body") opens Expand and the two frame transformers. Video 4 covers the teacher, training, metrics and weight files.

The machine (one frame):
1. Terms first: the **body** is everything before the head (video 2); the **body input** is frame transformer B's \`[192]\` per frame (not the raw token embedding). Condition \`[3]\` = pitch, voicing, energy. Audio 24 kHz; 80 frames/s; hop 300 samples (12.5 ms).
2. Source: harmonics at F0 up to ≈5 kHz (seeded start phases) → STFT window 1,200 → 601 bins → 1,803 features.
3. Trunk: cat(body, condition) 195→256 + source features 1,803→256 → 8 ConvNeXt blocks → 3×601 (magnitude, phase correction, aperiodic).
4. Spectrum = magnitude × phase-correction × source phasor + aperiodic × fixed table; iSTFT hop 300 → 300 samples for the frame.

Colours: amber is pitch / F0 / the harmonic source; teal is voicing; blue is energy / magnitude; green is the wave; violet is phase / the aperiodic table; grey is structure; white is text.

Sizes: drawings are schematic; spoken and on-screen numbers come from notes.md and the code.`,
  chapters: [intoTheHead, theSource, trunkAndWave, whyThisMachine],
});
