import { AulaThumbnail, m } from "@beff/aula";

import { arrow, chip, DIM, INK, PITCH, TOKEN, WAVE } from "./kit.ts";

/** The body as a strip of steps: Expand, A, B, and the body input of the head. */
export default AulaThumbnail(() =>
  m.VGroup(
    chip("Expand", "frame timeline", -5.0, 0, TOKEN),
    chip("A", "three curves", -1.7, 0, PITCH),
    chip("B", "mix → 192", 1.6, 0, INK),
    chip("body input", "192 / frame", 5.0, 0, WAVE),
    arrow([-3.4, 0], [-3.3, 0], DIM, 2),
    arrow([-0.1, 0], [0.0, 0], DIM, 2),
    arrow([3.2, 0], [3.4, 0], DIM, 2),
  ),
);
