import { AulaVideo } from "@beff/aula";

import { lexicon, theme } from "./kit.ts";
import oneFrame from "./01-one-frame.ts";
import theSource from "./02-the-source.ts";
import oneBlock from "./03-one-block.ts";
import eightBlocks from "./04-eight-blocks.ts";
import threeReadouts from "./05-three-readouts.ts";
import oneHarmonic from "./06-one-harmonic.ts";
import theNoise from "./07-the-noise.ts";
import backToSamples from "./08-back-to-samples.ts";
import inShort from "./09-in-short.ts";

export default AulaVideo({
  id: "inside-the-head",
  title: "Inside the Head",
  theme,
  lexicon,
  storyboard: `How the head of the narrator turns one frame into three hundred samples of sound, step by step, with the real values of the released model (v0.2.12). The video follows frame 66 of the sentence "At about eight steps a second.": the middle of the vowel of "eight", F0 203 Hz. Every value that a picture shows comes from \`05-inside-the-head/head.json\` (\`src/aula_voice/head_inside.py\` runs the real model). \`05-inside-the-head/notes.md\` lists the claims and the numbers. Clips in \`05-inside-the-head/samples/\` play with \`embed\`; the narration says which clip plays and never how it sounds.

Recurring objects (the kit draws each one):
- The frame strip (\`frameStrip\`, \`frameMarker\`): the sentence on a time axis, left to right. Violet token boxes at the bottom, each as wide as its frames; the green outline of the real wave above them (its peak in each frame). A white outline marks the followed frame (or a range of frames).
- The channel column (\`channelColumn\`): the values of one frame (195 inputs, 256 channels or 768 inner values), one horizontal tick per value from top to bottom, right for positive and left for negative. White for the channels of the trunk; violet for the body input.
- The bin axis (\`binAxis\`, \`binCurve\`): frequency from 0 to 12 kHz, left to right, 301 bins 40 Hz apart. An amber dashed line at the band limit (2,500.8 Hz), a faint amber line at the end of the soft edge (5,001.6 Hz). Curves over it are one value per bin. A log magnitude (\`logCurve\`, \`logGrid\`) always has one scale, natural log units from −14.5 to 4, with faint dashed lines at 0 and −10.
- The trunk row (\`trunkRow\`): a grey "first layer" box, eight grey blocks "1" to "8" and a grey "output layer" box, linked left to right along the top.
- The phasor dial (\`phasorDial\`, \`phasorArrow\`): a faint circle; angle 0 to the right, counter-clockwise. Amber arrow: the source phasor (length 1). Pink arc and arrow: the trunk's angle. Blue arrow: the output bin (its angle is the sum, its length the magnitude).
- Samples and the window (\`sampleTrace\`, \`hannHump\`): a line of samples left to right, and the Hann window as a grey hump.

Colours: amber = pitch, F0 and the harmonic source; teal = voicing; blue = level (energy, magnitude); pink = the trunk's phase; coral = the aperiodic part (noise); green = the wave (samples of sound); violet = tokens and the body input; white = the channels and the weights of the trunk, and the followed frame or bin; grey = structure.

Sizes: the curves, the columns, the arrow angles and lengths and the waves are real values from head.json. The boxes of the stages and the arrows between them are schematic.`,
  music: false,
  chapters: [oneFrame, theSource, oneBlock, eightBlocks, threeReadouts, oneHarmonic, theNoise, backToSamples, inShort],
});
