import { defineChapter, m, say, show } from "@beff/aula";

import { DIM, FAINT, INK, LABEL, paragraph, PITCH } from "./kit.ts";

export default defineChapter({
  heading: "Metrics",
  metaphor: "one measure that tracks twang, and a short quality bar for the ear.",
  rows: () => {
    const cppBox = m
      .Rectangle({ width: 8.5, height: 2.2 })
      .setStroke(LABEL, { width: 3, opacity: 1 })
      .setFill(FAINT, { opacity: 0.3 })
      .moveTo([0, 1.0]);
    const cppTitle = m.Text("CPP tracks twang", { fontSize: 30, color: INK }).moveTo([0, 1.55]);
    const cppBody = m.Text("student a little above Kokoro · small twang still open", { fontSize: 24, color: LABEL }).moveTo([
      0, 0.7,
    ]);
    // Clear of the CPP box bottom (box centre 1.0, height 2.2 → bottom −0.1).
    const tip = m.Text("milestone tables → docs", { fontSize: 22, color: DIM }).moveTo([0, -0.55]);

    const qualityBox = m
      .Rectangle({ width: 9.5, height: 2.4 })
      .setStroke(DIM, { width: 3, opacity: 1 })
      .setFill(FAINT, { opacity: 0.3 })
      .moveTo([0, 0.2]);
    const qualityTitle = m.Text("quality bar", { fontSize: 28, color: INK }).moveTo([0, 0.95]);
    const quality1 = m.Text("better than a tiny vocoder baseline", { fontSize: 26, color: DIM }).moveTo([0, 0.35]);
    const quality2 = m.Text("a bit below the teacher", { fontSize: 26, color: DIM }).moveTo([0, -0.2]);
    const quality3 = m.Text("ear decides · numbers support", { fontSize: 24, color: PITCH }).moveTo([0, -0.85]);

    return [
      paragraph`One measure, cepstral peak prominence — CPP — tracks a remaining "twang" risk: the student sits a little above Kokoro, so a small twang remains open. Full mel/STFT milestone tables live in the arch CSV.`({
        sources: ["04-learning-and-shipping/notes.md", "../docs/arch/run-6-arm-23.md"],
      }),
      say`One measure tracks a remaining risk: twang.`,
      show`A red-framed box named CPP tracks twang fades in, with a short line that the student sits a little above Kokoro, so a small twang is still open.``50%`((s) => {
        s.play(m.FadeIn(cppBox, cppTitle, cppBody));
      }),
      say`That measure is cepstral peak prominence, or CPP. The student sits a little above Kokoro on it. A small twang remains open.`,
      show`A dim tip under the box: milestone tables to docs.``25%`((s) => {
        s.play(m.FadeIn(tip));
      }),

      paragraph`The quality bar is simple: clearly better than a tiny vocoder baseline, a bit below the teacher, and the ear decides. Metallic-GAN risk detail and stress-test numbers live in the docs.`({
        sources: ["04-learning-and-shipping/notes.md", "../docs/model.md"],
      }),
      say`The quality bar is simple.`,
      show`The CPP box leaves. A grey quality box fades in: better than a tiny vocoder baseline, a bit below the teacher.``50%`((s) => {
        s.play(m.FadeOut(cppBox, cppTitle, cppBody, tip));
        s.play(m.FadeIn(qualityBox, qualityTitle, quality1, quality2));
      }),
      say`Better than a tiny vocoder baseline, a bit below the teacher.`,
      say`The ear decides. The numbers support it.`,
      show`An amber line under those two: ear decides, numbers support.``40%`((s) => {
        s.play(m.FadeIn(quality3));
      }),
    ];
  },
});
