import { AulaThumbnail, m } from "@beff/aula";

import { arrow, ENERGY, greyBox, label, PITCH, sinePoints, VOICE, WAVE } from "./kit.ts";

/** The head as a grey box: three curves go in on the left, and the wave comes out on the right. */
export default AulaThumbnail(() =>
  m.VGroup(
    ...[PITCH, VOICE, ENERGY].map((color, i) => arrow([-6, 1 - i], [-2.2, 1 - i], color, 4)),
    greyBox(0, 0, 4, 3.2),
    label("head", undefined, 40),
    arrow([2.2, 0], [3, 0], undefined, 4),
    m.VMobject().setPointsAsCorners(sinePoints(3.2, 6.4, 0, 0.9, 4)).setStroke(WAVE, { width: 5, opacity: 1 }),
  ),
);
