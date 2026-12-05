import { defineProject } from "@beff/aula";

import { lexicon, theme } from "./kit.ts";
import theTeacher from "./01-the-teacher.ts";
import labelsAndData from "./02-labels-and-data.ts";
import training from "./03-training.ts";
import metrics from "./04-metrics.ts";
import smallAndShipping from "./05-small-and-shipping.ts";
import inShort from "./06-in-short.ts";

export default defineProject({
  title: "Learning and Shipping",
  theme,
  lexicon,
  storyboard: `How the narrator of aula-voice (run 6, arm 23, release v0.2.0) learns from Kokoro and ships: the teacher, the pitch and duration labels, the training recipe, the metrics, the size and the weight files. Real curves come from \`curves.json\` through the kit. Teacher clips live in \`03-learning-and-shipping/samples/\`. A chapter that plays a sample uses \`embed\` and says which sample plays, never how it sounds. Every claim comes from a file of this repository; each paragraph names its files in \`sources\`. \`03-learning-and-shipping/notes.md\` lists the claims and the numbers.

This is video 3 of three. Video 1 ("How Speech Is Made") is the pipeline from tokens to wave. Video 2 ("The Head") is the convnext-src head.

Recurring objects (the kit draws each one, from \`curves.json\`):
- The token strip: violet boxes, one for each token, as wide as its length in frames.
- The pitch curve: amber on an octave axis; gaps where the frame is not voiced. A pitch tracker's curve over Kokoro's is red (\`LABEL\`).
- The wave: a green mirrored outline of peaks.
- Structure boxes: grey outlines for Kokoro, the student, the model and the weight files.
- Size bars: grey bars to the scale of the whole model (8,982,287 parameters).
- Metric rows: mel, STFT and CPP as numbers at the milestones of arm 23.

Colours: amber is pitch (and Kokoro's own F0), red is a tracker's label curve, teal is voicing, blue is energy, green is the wave, violet is tokens, grey is structure and plain references, white is text.

Sizes: curves and token widths are real data. Parameter bars and weight-file bars are to the stated counts and byte sizes. Boxes and arrows of structure are schematic.`,
  chapters: [theTeacher, labelsAndData, training, metrics, smallAndShipping, inShort],
});
