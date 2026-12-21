import { AulaThumbnail, m } from "@beff/aula";

import { plain } from "../shared/speech.ts";
import { curvesOf, stripRow } from "./rows.ts";

export default AulaThumbnail(() => {
  const { pitch, voicing, energy } = curvesOf(plain);
  return m.VGroup(pitch, voicing, energy, stripRow()).scaleToFitWidth(12).moveTo([0, 0]);
});
