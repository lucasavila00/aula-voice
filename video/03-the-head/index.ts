import { AulaVideo } from "@beff/aula";

import { lexicon, theme } from "./kit.ts";
import intoTheHead from "./01-into-the-head.ts";
import theSource from "./02-the-source.ts";
import trunkAndWave from "./03-trunk-and-wave.ts";
import whyThisMachine from "./04-in-short.ts";

export default AulaVideo({
  id: "the-head",
  title: "The Head",
  theme,
  lexicon,
  storyboard: `How the narrator's head works as one concrete machine (\`convnext-src\` in \`src/aula_voice/model.py\`). No research history. \`03-the-head/notes.md\` lists the numbers.

Chapter ideas:
1. **One frame through the head** — body input 192 → a row of 301 bins (magnitude as height, phase as angle) → STFT of a 600-sample window → iSTFT → hop 300 with 2× overlap-add → 300 new samples.
2. **The source** — pitch → harmonics at k·F0, full to 2.5 kHz, faded out by 5 kHz → source STFT features.
3. **Trunk to wave** — trunk fills magnitude, phase Δ, aperiodic on the bin grid; assemble; iSTFT out.
4. **Why this machine** — recap.

Colours (same across the four videos): amber = pitch / F0 / harmonic source; teal = voicing; blue = energy / magnitude (level); green = wave; violet = tokens / body input / phase marks; grey = structure and hop; white = text.

Sizes: schematic drawings; spoken numbers from notes.md and the code.`,
  music: false,
  chapters: [intoTheHead, theSource, trunkAndWave, whyThisMachine],
});
