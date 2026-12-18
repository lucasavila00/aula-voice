import { AulaVideo, say } from "@beff/aula";

import { theme } from "./kit.ts";

export default AulaVideo({
  id: "learning-and-shipping",
  title: say`Learning and Shipping`,
  theme,
  storyboard: `How the current narrator of aula-voice learns from Kokoro and ships: the teacher, the pitch and duration labels, the training recipe, the metrics, the size and the weight files. Real curves come from \`curves.json\` through the kit. Teacher clips live in \`04-learning-and-shipping/samples/\`. A chapter that plays a sample uses \`embed\` and says which sample plays, never how it sounds. Every claim comes from the current code and docs; research history stays in the docs. \`04-learning-and-shipping/notes.md\` lists the claims and the numbers.

Recurring objects (the kit draws each one, from \`curves.json\`):
- The token strip: violet boxes, one for each token, as wide as its length in frames.
- The pitch curve: amber on an octave axis; gaps where the frame is not voiced.
- The wave: a green mirrored outline of peaks.
- Structure boxes: grey outlines for Kokoro, the student, the model and the weight files.
- Size bars: grey bars to the scale of the whole model (8,982,287 parameters).
- Metric ideas: CPP / twang and a short quality bar.

Colours: amber is pitch (and Kokoro's own F0), red is a tracker's label curve, teal is voicing, blue is energy, green is the wave, violet is tokens, grey is structure and plain references, white is text.

Sizes: curves and token widths are real data. Parameter bars and weight-file bars are to the stated counts and byte sizes. Boxes and arrows of structure are schematic.`,
  music: false,
  thumbnail: () => import("./thumbnail.ts"),
  chapters: [
    () => import("./01-the-teacher.ts"),
    () => import("./02-labels-and-data.ts"),
    () => import("./03-training.ts"),
    () => import("./04-metrics.ts"),
    () => import("./05-small-and-shipping.ts"),
    () => import("./06-in-short.ts"),
  ],
});
