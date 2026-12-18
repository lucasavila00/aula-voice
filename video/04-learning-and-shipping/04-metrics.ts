import { AulaChapter, m, say, show } from "@beff/aula";

import { DIM, FAINT, INK, LABEL, paragraph } from "./kit.ts";

export default AulaChapter({
  id: "metrics",
  heading: say`Metrics`,
  metaphor: "CPP as a twang meter, with Kokoro's number beside the student's.",
  camera: "off",
  timeline: () => {
    const cppBox = m
      .Rectangle({ width: 9.2, height: 2.6 })
      .setStroke(LABEL, { width: 3, opacity: 1 })
      .setFill(FAINT, { opacity: 0.3 })
      .moveTo([0, 1.2]);
    const cppTitle = m.Text("CPP · cepstral peak prominence", { fontSize: 28, color: INK }).moveTo([0, 1.9]);
    const cppBody = m
      .Text("higher → more twang (metallic / nasal ring)", { fontSize: 24, color: LABEL })
      .moveTo([0, 1.15]);
    const cppNums = m.Text("Kokoro 1.049 · student 1.089", { fontSize: 26, color: INK }).moveTo([0, 0.5]);

    const qualityBox = m
      .Rectangle({ width: 9.5, height: 2.2 })
      .setStroke(DIM, { width: 3, opacity: 1 })
      .setFill(FAINT, { opacity: 0.3 })
      .moveTo([0, -0.9]);
    const qualityTitle = m.Text("target", { fontSize: 28, color: INK }).moveTo([0, -0.35]);
    const quality1 = m
      .Text("clearly better than tiny-voca (much smaller)", { fontSize: 24, color: DIM })
      .moveTo([0, -0.95]);
    const quality2 = m.Text("a bit below Kokoro", { fontSize: 26, color: DIM }).moveTo([0, -1.5]);

    return [
      paragraph`Twang is a metallic or nasal ring in the voice.`({
        sources: ["04-learning-and-shipping/notes.md", "../docs/arch/run-6-arm-23.md"],
      }),
      say`Twang is a metallic or nasal ring in the voice.`,
      show`A red-framed box fades in: CPP, cepstral peak prominence, with a line that higher means more twang.``50%`((s) => {
        s.play(m.FadeIn(cppBox, cppTitle, cppBody));
      }),

      paragraph`Cepstral peak prominence — CPP — rises with that ring. Kokoro sits at one point zero four nine; the student sits at one point zero eight nine — a small gap that means a slightly stronger metallic ring than the teacher.`({
        sources: ["04-learning-and-shipping/notes.md", "../docs/arch/run-6-arm-23.md"],
      }),
      say`Cepstral peak prominence, or CPP, rises with that ring. Kokoro sits at one point zero four nine, and the student at one point zero eight nine. That small gap means a slightly stronger metallic ring than the teacher's.`,
      show`Under the line, the two numbers: Kokoro one point zero four nine, student one point zero eight nine.``15%`((s) => {
        s.play(m.FadeIn(cppNums));
      }),

      paragraph`The quality target is clearly better than tiny-voca — a much smaller open model — and a bit below Kokoro: less consonant detail, flatter prosody on questions and long sentences.`({
        sources: ["04-learning-and-shipping/notes.md", "../docs/model.md", "../README.md"],
      }),
      say`The quality target is clearly better than tiny-voca — a much smaller open model — and a bit below Kokoro.`,
      show`The CPP box leaves. A grey target box fades in: clearly better than tiny-voca, a bit below Kokoro.``50%`((s) => {
        s.play(m.FadeOut(cppBox, cppTitle, cppBody, cppNums));
        s.play(m.FadeIn(qualityBox, qualityTitle, quality1, quality2));
      }),
    ];
  },
});
