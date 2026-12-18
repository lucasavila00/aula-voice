import { AulaThumbnail, m } from "@beff/aula";

import { energyCurve, frames, pitchCurve, sample, tokenStrip, voicingBar, waveShape } from "./kit.ts";

/** The plain sample as a stack: its token strip, pitch curve, voicing bar, energy curve and wave. */
export default AulaThumbnail(() => {
  const s = sample("main-plain");
  const total = frames(s);
  const row = (bottom: number, top: number) => ({ left: -6, right: 6, bottom, top });
  return m.VGroup(
    tokenStrip(s.tokens, row(-3.4, -2.6), total, { symbols: false }),
    pitchCurve(s.hz, row(0.9, 3.4), total),
    voicingBar(s.voiced, row(0.3, 0.6), total),
    energyCurve(s.energy, row(-1.2, 0.1), total),
    waveShape(s.peak, row(-2.4, -1.4), total),
  );
});
