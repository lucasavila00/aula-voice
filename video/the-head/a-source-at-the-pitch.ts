import { AulaChapter, m, say, show } from "@beff/aula";
import { paragraph } from "@beff/aula-method";

import { type Box, DIM, label, PITCH } from "../shared/look.ts";
import { bins, binX, head, HZ, samples } from "./frame.ts";

const LINES: Box = { left: -3.2, right: 6.2, bottom: 0, top: 0 };
const TOP: Box = { left: -6.2, right: 6.2, bottom: 0.9, top: 2.5 };
const LOW: Box = { left: -6.2, right: 6.2, bottom: -1.9, top: -0.3 };
const row = (y: number): Box => ({ ...LINES, bottom: y - 0.35, top: y + 0.35 });
const tone = (k: number) =>
  Array.from({ length: head.settings.window }, (_, n) => Math.cos((2 * Math.PI * k * HZ * n) / head.settings.sample_rate));

export default AulaChapter({
  id: "a-source-at-the-pitch",
  heading: say`A source at the pitch`,
  metaphor: "a stack of plain waves falls together into one amber wave.",
  camera: "breathe",
  timeline: () => {
    const rows = [1, 2, 3].map((k) => {
      const y = 3.05 - k * 1.05;
      return {
        wave: samples(tone(k), row(y), 1, PITCH),
        name: label(`${Math.round(k * HZ)} Hz`, PITCH, 34).moveTo([-4.7, y]),
      };
    });
    const more = m.VGroup(...[0, 1, 2].map((i) => m.Dot([1.5, -0.8 - i * 0.25], { radius: 0.05, color: PITCH })));
    const source = samples(head.source.samples, LOW, 2.7, PITCH);
    const bars = bins(head.source.magnitude, TOP, PITCH);
    const guide = (bin: number, text: string) => {
      const x = binX(TOP, bin);
      return m.VGroup(
        m.DashedLine([x, 0.75], [x, 2.55], { color: DIM, strokeWidth: 2 }),
        label(text, DIM, 28).moveTo([Math.min(x, 5.9), 0.4]),
      );
    };
    const edge = guide(62, "2,500 Hz");
    const end = guide(124, "5,000 Hz");
    return [
      paragraph`The head builds a source from the pitch of the frame.`({
        sources: ["../docs/model.md", "../src/aula_voice/model.py", "the-head/head.json"],
      }),
      say`The pitch of this frame is two hundred three hertz.`,
      show`one amber wave is drawn, with its frequency at the left``40%`((s) => {
        const first = rows[0];
        if (first) s.play(m.FadeIn(first.name), m.Create(first.wave));
      }),
      say`Before the network starts, the head builds a source from this one number.`,
      show`the amber wave swells once``40%`((s) => {
        const first = rows[0];
        if (first) s.play(m.Indicate(first.wave, { scaleFactor: 1.15, color: "#FFFFFF" }));
      }),
      paragraph`The source adds a wave at the pitch, at two times the pitch, at three times, and so on.`({
        sources: ["../docs/model.md", "../src/aula_voice/model.py", "the-head/head.json"],
      }),
      say`It takes a wave at the pitch, one at two times the pitch, one at three times, and so on.`,
      show`two faster waves are drawn under the first, then three dots``50%`((s) => {
        for (const r of rows.slice(1)) s.play(m.FadeIn(r.name), m.Create(r.wave));
        s.play(m.FadeIn(more));
      }),
      say`The sum of all these waves is the source.`,
      show`the waves fall together into one amber wave with many ripples``50%`((s) => {
        s.play(m.FadeOut(...rows.map((r) => r.name), more), ...rows.map((r) => m.ReplacementTransform(r.wave, source.copy())), {
          runTime: 1.5,
        });
      }),

      paragraph`All waves of the source have one strength up to 2.5 kilohertz, and fade to nothing at 5.`({
        sources: ["../docs/model.md", "../src/aula_voice/model.py", "the-head/head.json"],
      }),
      say`As bins, the source is a row of peaks, one for each wave.`,
      show`over the amber wave, a row of amber bars grows, with a peak at each step of the pitch``50%`((s) => {
        s.play(m.LaggedStart(...bars.split().map((b) => m.GrowFromEdge(b, m.DOWN)), { lagRatio: 0.02 }));
      }),
      say`The waves have the same strength up to two and a half kilohertz, then they fade out.`,
      show`a dashed line comes in where the peaks begin to fall, and one where they end``60%`((s) => {
        s.play(m.FadeIn(edge));
        s.play(m.FadeIn(end));
      }),
      say`The source knows the pitch, but it does not know the vowel.`,
    ];
  },
});
