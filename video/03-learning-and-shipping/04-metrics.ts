import { defineChapter, m, say, show } from "@beff/aula";

import { DIM, FAINT, INK, LABEL, paragraph, PITCH, WAVE } from "./kit.ts";

const NAME_SIZE = 24;

type Point = { step: number; mel: number; stft: number; cpp: number };

const POINTS: Point[] = [
  { step: 8_000, mel: 0.2275, stft: 0.7538, cpp: 1.093 },
  { step: 12_000, mel: 0.2654, stft: 0.7885, cpp: 1.016 },
  { step: 20_000, mel: 0.2616, stft: 0.7721, cpp: 1.021 },
  { step: 50_000, mel: 0.2350, stft: 0.7070, cpp: 1.089 },
];
const KOKORO_CPP = 1.049;

const COL = { step: -5.6, mel: -2.4, stft: 0.6, cpp: 3.6 };

function stepLabel(step: number, y: number): m.Mobject {
  const text = step >= 1000 ? `${step / 1000}k` : `${step}`;
  return m.Text(text, { fontSize: NAME_SIZE, color: INK }).moveTo([COL.step, y], { alignedEdge: m.LEFT });
}

export default defineChapter({
  heading: "Metrics",
  metaphor: "three measured rows at the milestones of arm 23, with Kokoro's CPP as a fixed mark.",
  rows: () => {
    const header = m.Text("arm 23 milestones", { fontSize: 28, color: DIM }).moveTo([0, 2.85]);
    const cols = [
      m.Text("step", { fontSize: NAME_SIZE, color: DIM }).moveTo([COL.step, 2.35], { alignedEdge: m.LEFT }),
      m.Text("mel", { fontSize: NAME_SIZE, color: WAVE }).moveTo([COL.mel, 2.35], { alignedEdge: m.LEFT }),
      m.Text("STFT", { fontSize: NAME_SIZE, color: PITCH }).moveTo([COL.stft, 2.35], { alignedEdge: m.LEFT }),
      m.Text("CPP", { fontSize: NAME_SIZE, color: LABEL }).moveTo([COL.cpp, 2.35], { alignedEdge: m.LEFT }),
    ];

    const rows = POINTS.map((p, i) => {
      const y = 1.7 - i * 0.75;
      const rule = m.Line([COL.step, y - 0.28], [5.8, y - 0.28]).setStroke(FAINT, { width: 1.5, opacity: 1 });
      return {
        y,
        label: stepLabel(p.step, y),
        rule,
        melVal: m.Text(p.mel.toFixed(4), { fontSize: 26, color: WAVE }).moveTo([COL.mel, y], { alignedEdge: m.LEFT }),
        stftVal: m.Text(p.stft.toFixed(4), { fontSize: 26, color: PITCH }).moveTo([COL.stft, y], { alignedEdge: m.LEFT }),
        cppVal: m.Text(p.cpp.toFixed(3), { fontSize: 26, color: LABEL }).moveTo([COL.cpp, y], { alignedEdge: m.LEFT }),
      };
    });

    const bumpRing = m
      .RoundedRectangle({ width: 11.8, height: 0.7, cornerRadius: 0.12 })
      .setStroke(INK, { width: 3, opacity: 0.9 })
      .setFill(INK, { opacity: 0 })
      .moveTo([0.1, rows[1]!.y]);

    const kokoroLabel = m
      .Text(`Kokoro CPP ${KOKORO_CPP}`, { fontSize: 26, color: DIM })
      .moveTo([0, -1.85]);
    const twangNote = m.Text("50k CPP 1.089 · twang still open", { fontSize: 26, color: LABEL }).moveTo([0, -2.55]);

    const qualityBox = m
      .Rectangle({ width: 10.5, height: 2.6 })
      .setStroke(DIM, { width: 3, opacity: 1 })
      .setFill(FAINT, { opacity: 0.3 })
      .moveTo([0, 0.35]);
    const qualityTitle = m.Text("expected quality (plan)", { fontSize: 28, color: INK }).moveTo([0, 1.15]);
    const quality1 = m.Text("clearly better than tiny-voca", { fontSize: 26, color: DIM }).moveTo([0, 0.55]);
    const quality2 = m.Text("a bit below Kokoro", { fontSize: 26, color: DIM }).moveTo([0, 0.05]);
    const quality3 = m.Text("risk: metallic (small-head GAN) · plan has fallback", { fontSize: 22, color: LABEL }).moveTo([0, -0.5]);
    const stress = m.Text("pitch stress test: error and glide vs Kokoro F0", { fontSize: 24, color: PITCH }).moveTo([0, -1.45]);

    return [
      paragraph`On arm 23, mel, STFT and CPP are scored at the milestones; the GAN starts at 8,000 steps, so mel and STFT rise at 12,000 and then fall again.`({
        sources: [
          "03-learning-and-shipping/notes.md",
          "../docs/arch/run-6-arm-23.md",
          "../docs/arch/run-6-arm-23-metrics.csv",
          "../docs/adr/001-run-6-narrator-head.md",
        ],
      }),
      say`The scores are mel, STFT and CPP, at the milestones of arm twenty-three.`,
      show`The title arm 23 milestones fades in, with three column names: mel in green, STFT in amber, CPP in red. Texts on screen: 4.``25%`((s) => {
        s.play(m.FadeIn(header, ...cols));
      }),
      say`At eight thousand steps, before the GAN is fully on.`,
      show`The first milestone row fades in: 8k with its mel, STFT and CPP values in three columns. Texts on screen: 7.``40%`((s) => {
        const r = rows[0]!;
        s.play(m.FadeIn(r.label, r.melVal, r.stftVal, r.cppVal, r.rule));
      }),
      say`At twelve thousand, mel and STFT rise: the GAN has started.`,
      show`The 12k row fades in under it. A thin ring closes around that row. Texts on screen: 8.``50%`((s) => {
        const r = rows[1]!;
        s.play(m.FadeIn(r.label, r.melVal, r.stftVal, r.cppVal, r.rule), m.Create(bumpRing));
      }),
      say`At twenty thousand and at fifty thousand, mel and STFT fall again.`,
      show`The ring leaves. The 20k and 50k rows fade in under the first two. Texts on screen: 8.``50%`((s) => {
        s.play(m.FadeOut(bumpRing));
        for (const r of [rows[2]!, rows[3]!]) {
          s.play(m.FadeIn(r.label, r.melVal, r.stftVal, r.cppVal, r.rule));
        }
      }),

      paragraph`CPP follows the owner's twang: above Kokoro's 1.049 is more twang; at 50,000 steps arm 23 is at 1.089, so a small twang remains open.`({
        sources: [
          "03-learning-and-shipping/notes.md",
          "../docs/arch/run-6-arm-23.md",
          "../docs/adr/001-run-6-narrator-head.md",
        ],
      }),
      say`CPP is the measure that follows the twang.`,
      say`Kokoro's CPP is one point oh four nine.`,
      show`Under the table, Kokoro's CPP value fades in. Texts on screen: 8.``40%`((s) => {
        s.play(m.FadeIn(kokoroLabel));
      }),
      say`At fifty thousand steps, arm twenty-three is at one point oh eight nine. A small twang remains open.`,
      show`A red note under that mark names the 50k CPP and that the twang is still open. Texts on screen: 8.``40%`((s) => {
        s.play(m.FadeIn(twangNote));
      }),

      paragraph`The quality plan says the student should be clearly better than tiny-voca and a bit below Kokoro; the largest risk is a metallic sound from adversarial training of a small head, and the plan has a fallback; the pitch stress test on probe 0 measures pitch error and glide against Kokoro's F0, without claiming how a sample sounds.`({
        sources: ["03-learning-and-shipping/notes.md", "../docs/model.md", "../docs/adr/001-run-6-narrator-head.md"],
      }),
      say`The quality plan puts the student clearly better than tiny-voca, and a bit below Kokoro.`,
      show`The metric table leaves. A grey box named expected quality fades in, with two short lines: clearly better than tiny-voca, a bit below Kokoro. Texts on screen: 4.``40%`((s) => {
        s.play(
          m.FadeOut(
            header,
            ...cols,
            ...rows.flatMap((r) => [r.label, r.melVal, r.stftVal, r.cppVal, r.rule]),
            kokoroLabel,
            twangNote,
          ),
        );
        s.play(m.FadeIn(qualityBox, qualityTitle, quality1, quality2));
      }),
      say`The largest risk is a metallic sound from adversarial training of a small head. The plan has a fallback.`,
      show`A red risk line fades in inside the box: metallic risk from a small-head GAN, and that the plan has a fallback. Texts on screen: 5.``40%`((s) => {
        s.play(m.FadeIn(quality3));
      }),
      say`A pitch stress test on probe zero measures error and glide against Kokoro's own pitch curve.`,
      show`Under the box, a short amber line names the pitch stress test. Texts on screen: 6.``40%`((s) => {
        s.play(m.FadeIn(stress));
      }),
    ];
  },
});
