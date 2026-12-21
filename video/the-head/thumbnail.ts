import { AulaThumbnail, m } from "@beff/aula";

import { bins, head, samples } from "./frame.ts";
import { PITCH } from "../shared/look.ts";

export default AulaThumbnail(() =>
  m.VGroup(
    bins(head.source.magnitude, { left: -6, right: 6, bottom: 0.4, top: 3 }, PITCH),
    samples(head.istft.output, { left: -6, right: 6, bottom: -3, top: -0.4 }, 0.42),
  ),
);
