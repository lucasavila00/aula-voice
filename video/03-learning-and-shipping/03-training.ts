import { defineChapter, m, pronounce, say, show } from "@beff/aula";

import { DIM, FAINT, INK, paragraph, PITCH } from "./kit.ts";

const NAME_SIZE = 26;

function row(label: string, value: string, y: number): { label: m.Mobject; value: m.Mobject; rule: m.Mobject } {
  return {
    label: m.Text(label, { fontSize: NAME_SIZE, color: DIM }).moveTo([-6.4, y], { alignedEdge: m.LEFT }),
    value: m.Text(value, { fontSize: NAME_SIZE, color: INK }).moveTo([-2.2, y], { alignedEdge: m.LEFT }),
    rule: m
      .Line([-6.4, y - 0.28], [6.4, y - 0.28])
      .setStroke(FAINT, { width: 1.5, opacity: 1 }),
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
  metaphor: "a recipe card that fills one setting at a time, then a milestone mark for the release.",
  rows: () => {
    const y0 = 2.55;
    const gap = 0.72;
    const rows = [
      row("data", "full-012 · ~25 h bf_emma", y0),
      row("labels", "--pitch-labels kokoro", y0 - gap),
      row("head", "convnext-src · seeded · 5 kHz", y0 - 2 * gap),
      row("losses", "mel 10 · STFT 2 · phase 2", y0 - 3 * gap),
      row("GAN", "ratio 0.7 · FM 30 · 2×8,192", y0 - 4 * gap),
      row("forcing", "hold 3k · ramp off 7k", y0 - 5 * gap),
      row("AdamW", "lr 3e-4 · warm 1k · half 100k · clip 10", y0 - 6 * gap),
    ];
    const batchLine = m.Text("batch ≤ 12,800 frames · 16 utterances · bf16 · RTX 4090 · seed 20261201", {
      fontSize: 22,
      color: DIM,
    }).moveTo([0, y0 - 7 * gap]);

    const release = chip("v0.2.0 = arm 23 @ 50,000", [0, 0.4], 7.2);
    const milestones = m.Text("milestones: every 2k to 20k, then every 10k", {
      fontSize: 24,
      color: DIM,
    }).moveTo([0, -0.6]);
    const scaleOpen = m.Text("scale toward 200k is open", { fontSize: 24, color: PITCH }).moveTo([0, -1.3]);

    return [
      paragraph`Run 6 trains on full-012-kokoro-f0-phonevoice-durfix (about 25 hours of Kokoro bf_emma) with --pitch-labels kokoro and the convnext-src head flags of arm 23.`({
        sources: [
          "03-learning-and-shipping/notes.md",
          "../docs/arch/run-6-arm-23.md",
          "../docs/adr/001-run-6-narrator-head.md",
          "../scripts/run6.sh",
        ],
      }),
      say`Training is one recipe. Here is the data.`,
      show`A recipe row appears: data on the left, full-012 and about twenty-five hours of bf_emma on the right, with a faint rule under it. Texts on screen: 2.``40%`((s) => {
        s.play(m.FadeIn(rows[0]!.label, rows[0]!.value, rows[0]!.rule));
      }),
      say`The pitch labels are Kokoro's own curve, with phoneme voicing.`,
      show`A second row grows under it: labels, then the flag --pitch-labels kokoro. Texts on screen: 4.``40%`((s) => {
        s.play(m.FadeIn(rows[1]!.label, rows[1]!.value, rows[1]!.rule));
      }),
      say`The head is ${pronounce("convnext-src", { say: "conv next source" })}, with a seeded source, an aperiodic part, and a five kilohertz limit.`,
      show`A third row: head, then convnext-src, seeded, five kilohertz. Texts on screen: 6.``40%`((s) => {
        s.play(m.FadeIn(rows[2]!.label, rows[2]!.value, rows[2]!.rule));
      }),

      paragraph`Loss weights put mel at ten, STFT and phase at two; the GAN starts at step 8,000 with ratio 0.7, a ramp of 3,000 steps, feature matching 30, and two crops of 8,192 samples; teacher forcing holds for 3,000 steps and then ramps off over 7,000.`({
        sources: ["03-learning-and-shipping/notes.md", "../docs/arch/run-6-arm-23.md"],
      }),
      say`The losses weight mel at ten, and STFT and phase at two.`,
      show`A fourth row: losses, then mel ten, STFT two, phase two. Texts on screen: 8.``40%`((s) => {
        s.play(m.FadeIn(rows[3]!.label, rows[3]!.value, rows[3]!.rule));
      }),
      say`The GAN starts at step eight thousand, with ratio zero point seven.`,
      show`A fifth row: GAN, then ratio zero point seven, feature matching thirty, and two crops of eight thousand one hundred ninety-two. Texts on screen: 8.``40%`((s) => {
        s.play(m.FadeIn(rows[4]!.label, rows[4]!.value, rows[4]!.rule));
      }),
      say`Feature matching is thirty, with two crops of eight thousand one hundred ninety-two samples.`,
      say`Teacher forcing holds for three thousand steps, then ramps off over seven thousand.`,
      show`A sixth row: forcing, then hold three thousand, ramp off seven thousand. Texts on screen: 8.``40%`((s) => {
        s.play(m.FadeIn(rows[5]!.label, rows[5]!.value, rows[5]!.rule));
      }),

      paragraph`The optimizer is AdamW at learning rate 3e-4, warmup 1,000 steps, half-life 100,000, gradient clip 10, seed 20261201, on an RTX 4090 in bf16, with a batch of at most 12,800 frames and 16 utterances. Release v0.2.0 is arm 23 at step 50,000.`({
        sources: [
          "03-learning-and-shipping/notes.md",
          "../docs/arch/run-6-arm-23.md",
          "../docs/adr/001-run-6-narrator-head.md",
        ],
      }),
      say`The optimizer is AdamW, at three times ten to the minus four.`,
      show`A seventh row: AdamW, learning rate, warmup, half-life and clip. Texts on screen: 8.``40%`((s) => {
        s.play(m.FadeIn(rows[6]!.label, rows[6]!.value, rows[6]!.rule));
      }),
      say`Warmup is one thousand steps. The half-life is one hundred thousand. The gradient clip is ten.`,
      say`The batch is at most twelve thousand eight hundred frames and sixteen utterances, in bf16, on an RTX four thousand ninety, with seed twenty twenty-six twelve oh one.`,
      show`A last line under the rows names the batch, bf16, the RTX 4090 and the seed. Texts on screen: 8.``40%`((s) => {
        s.play(m.FadeIn(batchLine));
      }),
      say`The release is arm twenty-three at fifty thousand steps.`,
      show`The recipe rows leave. A large chip named v0.2.0 equals arm 23 at 50,000 fades in at the centre. Under it, the milestone rule fades in, and then a short amber note that the scale toward two hundred thousand is still open. Texts on screen: 3.``50%`((s) => {
        s.play(m.FadeOut(...rows.flatMap((r) => [r.label, r.value, r.rule]), batchLine));
        s.play(m.FadeIn(release));
        s.play(m.FadeIn(milestones, scaleOpen));
      }),
    ];
  },
});
