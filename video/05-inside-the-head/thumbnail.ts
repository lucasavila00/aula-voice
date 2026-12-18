import { AulaThumbnail, m } from "@beff/aula";

import { frameMarker, frameStrip } from "./kit.ts";

/** The sentence as a frame strip, with one frame marked: the frame that the video follows. */
export default AulaThumbnail(() => {
  const box = { left: -6, right: 6, bottom: -2.5, top: 2.5 };
  return m.VGroup(frameStrip(box), frameMarker(box));
});
