import { defineChapter, m, say, show } from "@beff/aula";

import { DIM, FAINT, INK, paragraph, PITCH } from "./kit.ts";

const NAME_SIZE = 26;

function row(label: string, value: string, y: number): { label: m.Mobject; value: m.Mobject; rule: m.Mobject } {
  return {
    label: m.Text(label, { fontSize: NAME_SIZE, color: DIM }).moveTo([-6.4, y], { alignedEdge: m.LEFT }),
    value: m.Text(value, { fontSize: NAME_SIZE, color: INK }).moveTo([-1.6, y], { alignedEdge: m.LEFT }),
    rule: m.Line([-6.4, y - 0.28], [6.4, y - 0.28]).setStroke(FAINT, { width: 1.5, opacity: 1 }),
  };
}

function chip(text: string, center: m.Point, width: number): m.Mobject {
  const rect = m
    .Rectangle({ width, height: 0.85 })
    .setStroke(DIM, { width: 3, opacity: 1 })
    .setFill(FAINT, { opacity: 0.35 })
    .moveTo(center);
  const label = m.Text(text, { fontSize: 26, color: INK }).moveTo(center);
  return m.VGroup(rect, label);
}

export default defineChapter({
  heading: "Training",
  metaphor: "a short recipe card: teacher data, the chosen head, when the GAN starts, then the release step.",
  rows: () => {
    const y0 = 1.8;
    const gap = 0.85;
    const rows = [
      row("data", "~25 h of Kokoro audio", y0),
      row("labels", "Kokoro's own pitch curve", y0 - gap),
      row("head", "the source head from video 2", y0 - 2 * gap),
      row("GAN", "starts mid-training", y0 - 3 * gap),
    ];
    const release = chip("v0.2.0 = arm 23 @ 50,000", [0, -1.5], 7.2);

    return [
      paragraph`Training is a short recipe: about twenty-five hours of Kokoro teacher audio, Kokoro's own pitch labels, the chosen source head, and a GAN that starts mid-training. Loss weights, optimizer schedule, batch sizes and seeds live in the arch doc.`({
        sources: [
          "03-learning-and-shipping/notes.md",
          "../docs/arch/run-6-arm-23.md",
          "../docs/adr/001-run-6-narrator-head.md",
        ],
      }),
      say`Training is one short recipe.`,
      say`The data is about twenty-five hours of Kokoro audio.`,
      show`A recipe row appears: data, then about twenty-five hours of Kokoro audio.``40%`((s) => {
        s.play(m.FadeIn(rows[0]!.label, rows[0]!.value, rows[0]!.rule));
      }),
      say`The pitch labels are Kokoro's own curve.`,
      show`A second row: labels, then Kokoro's own pitch curve.``40%`((s) => {
        s.play(m.FadeIn(rows[1]!.label, rows[1]!.value, rows[1]!.rule));
      }),
      say`The head is the source head from the last video.`,
      show`A third row: head, then the source head from video 2.``40%`((s) => {
        s.play(m.FadeIn(rows[2]!.label, rows[2]!.value, rows[2]!.rule));
      }),
      say`A GAN starts mid-training to sharpen the wave.`,
      show`A fourth row: GAN, then starts mid-training.``40%`((s) => {
        s.play(m.FadeIn(rows[3]!.label, rows[3]!.value, rows[3]!.rule));
      }),
      say`The release is arm twenty-three at fifty thousand steps.`,
      show`The recipe rows leave. A large chip named v0.2.0 equals arm 23 at 50,000 fades in.``50%`((s) => {
        s.play(m.FadeOut(...rows.flatMap((r) => [r.label, r.value, r.rule])));
        s.play(m.FadeIn(release));
      }),
      say`The rest of the schedule is in the docs.`,
      show`A short amber note under the chip: schedule details → docs.``25%`((s) => {
        const tip = m.Text("schedule details → docs", { fontSize: 22, color: PITCH }).moveTo([0, -2.4]);
        s.play(m.FadeIn(tip));
      }),
    ];
  },
});
