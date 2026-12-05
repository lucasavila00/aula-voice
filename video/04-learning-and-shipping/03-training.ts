import { defineChapter, m, say, show } from "@beff/aula";

import { DIM, FAINT, INK, paragraph, WAVE } from "./kit.ts";

const NAME_SIZE = 26;

function row(label: string, value: string, y: number): { label: m.Mobject; value: m.Mobject; rule: m.Mobject } {
  return {
    label: m.Text(label, { fontSize: NAME_SIZE, color: DIM }).moveTo([-6.4, y], { alignedEdge: m.LEFT }),
    value: m.Text(value, { fontSize: NAME_SIZE, color: INK }).moveTo([-1.6, y], { alignedEdge: m.LEFT }),
    rule: m.Line([-6.4, y - 0.28], [6.4, y - 0.28]).setStroke(FAINT, { width: 1.5, opacity: 1 }),
  };
}

export default defineChapter({
  heading: "Training",
  metaphor: "predict, compare to the teacher, then a GAN that scores how real the wave looks.",
  rows: () => {
    const y0 = 2.0;
    const gap = 0.95;
    const rows = [
      row("predicts", "durations · pitch · voicing · energy · wave", y0),
      row("compares to", "Kokoro audio + labels (~25 h)", y0 - gap),
      row("losses", "mel · STFT · pitch · duration · …", y0 - 2 * gap),
      row("GAN", "from step 8,000 · scores realism", y0 - 3 * gap),
    ];
    const ganNote = m
      .Text("second network · pushes the wave toward natural sound", { fontSize: 22, color: WAVE })
      .moveTo([0, -2.35]);

    return [
      paragraph`The student predicts durations, pitch, voicing, energy and the wave. Training compares those predictions to Kokoro's audio and labels on about twenty-five hours of speech. Reconstruction losses (mel, STFT, pitch, duration and the rest) pull the student toward the teacher. From step eight thousand, a GAN — a second network that scores how real short crops of the wave look — starts and ramps up, so the student also learns to fool that judge.`({
        sources: ["04-learning-and-shipping/notes.md", "../docs/arch/run-6-arm-23.md", "../docs/model.md"],
      }),
      say`The student predicts durations, pitch, voicing, energy and the wave.`,
      show`A recipe row appears: predicts, then durations, pitch, voicing, energy and wave.``40%`((s) => {
        s.play(m.FadeIn(rows[0]!.label, rows[0]!.value, rows[0]!.rule));
      }),
      say`Training compares those predictions to Kokoro's audio and labels — about twenty-five hours of speech.`,
      show`A second row: compares to, then Kokoro audio and labels, about twenty-five hours.``40%`((s) => {
        s.play(m.FadeIn(rows[1]!.label, rows[1]!.value, rows[1]!.rule));
      }),
      say`Reconstruction losses — mel, STFT, pitch, duration and the rest — pull the student toward the teacher.`,
      show`A third row: losses, then mel, STFT, pitch, duration and more.``40%`((s) => {
        s.play(m.FadeIn(rows[2]!.label, rows[2]!.value, rows[2]!.rule));
      }),
      say`From step eight thousand, a GAN starts: a second network that scores how real short crops of the wave look, so the student also learns to fool that judge.`,
      show`A fourth row: GAN, then from step eight thousand, scores realism. A green note under the card: second network, pushes the wave toward natural sound.``50%`((s) => {
        s.play(m.FadeIn(rows[3]!.label, rows[3]!.value, rows[3]!.rule));
        s.play(m.FadeIn(ganNote));
      }),
    ];
  },
});
