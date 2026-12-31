import { AulaChapter, m, say, show } from "@beff/aula";
import { paragraph } from "@beff/aula-method";

import { type Box, DIM, ENERGY, label, midY, NOISE, PITCH, TEACHER, TOKEN, WAVE } from "../shared/look.ts";
import { kokoro, student, waveBars } from "../shared/speech.ts";
import { LOW, studentWave, teacherWave, TOP } from "./pair.ts";

/** Milliseconds of the three windows of the spectrum loss: 512, 1,024 and 2,048 samples. */
const WINDOWS = [512, 1024, 2048].map((samples) => (samples / 24000) * 1000);
/** The frames that the pictures of the windows show: half a second. */
const NEAR = 40;
/** The silent frames before the first sound of the student: without them, both waves start at the same place. */
const LEAD = 4;

export default AulaChapter({
  id: "practice",
  heading: say`Practice`,
  metaphor: "two waves, one over the other, that windows and then critics compare.",
  camera: "breathe",
  timeline: () => {
    const target = teacherWave(TOP);
    const attempt = studentWave(LOW);
    const targetName = label("teacher", TEACHER).moveTo([-5.6, 2.4]);
    const attemptName = label("student", WAVE).moveTo([-5.6, 0.1]);
    const checks = m.VGroup(
      ...(
        [
          ["length", TOKEN],
          ["pitch", PITCH],
          ["energy", ENERGY],
          ["sound", WAVE],
        ] as const
      ).map(([name, color], i) => {
        const box = m.RoundedRectangle({ width: 2.6, height: 1, cornerRadius: 0.15, color, strokeWidth: 3 });
        box.setFill(color, { opacity: 0.15 });
        return m.VGroup(box, label(name, color, 34)).moveTo([(i - 1.5) * 3, 0.4]);
      }),
    );
    const near = waveBars(kokoro.peak.slice(0, NEAR), TOP, TEACHER);
    const nearStudent = waveBars(student.peak.slice(LEAD, LEAD + NEAR), LOW);
    const unit = (TOP.right - TOP.left) / (NEAR * 12.5);
    const pane = (box: Box, i: number) => {
      const width = (WINDOWS[i] ?? 0) * unit;
      const x = [-4.8, -1.9, 2.4][i] ?? 0;
      const rect = m.Rectangle({ width, height: 1.55, color: PITCH, strokeWidth: 4 }).setFill(PITCH, { opacity: 0.2 });
      return rect.moveTo([x, midY(box)]);
    };
    const panes = m.VGroup(...[0, 1, 2].flatMap((i) => [pane(TOP, i), pane(LOW, i)]));
    const times = m.VGroup(
      ...["21 ms", "43 ms", "85 ms"].map((text, i) => label(text, PITCH).moveTo([[-4.8, -1.9, 2.4][i] ?? 0, 0.2])),
    );
    const critics = m.VGroup(
      ...Array.from({ length: 8 }, (_, i) =>
        m
          .Circle({ radius: 0.42, color: NOISE, strokeWidth: 4 })
          .setFill(NOISE, { opacity: 0.2 })
          .moveTo([(i - 3.5) * 1.2, 0.2]),
      ),
    );
    const real = label("teacher", TEACHER).moveTo([-5.6, 2.4]);
    const made = label("student", WAVE).moveTo([-5.6, -0.45]);
    const far = teacherWave({ ...TOP, bottom: 0.95, top: 2.1 });
    const farStudent = studentWave({ ...LOW, bottom: -1.95, top: -0.8 });
    return [
      paragraph`The student says a text, and the training measures how far it is from the teacher.`({
        sources: ["../src/aula_voice/pretrain.py", "shared/curves.json"],
      }),
      say`Then the student practises, it says a text that the teacher has said.`,
      show`the teal wave of the teacher is at the top, and the white wave of the student is drawn under it``40%`((s) => {
        s.play(m.FadeIn(target, targetName));
        s.play(m.FadeIn(attemptName), m.Create(attempt));
      }),
      say`The training compares the two, in the lengths, the pitch, the energy and the sound.`,
      show`the waves leave, and four boxes with these names come in, one after the other``40%`((s) => {
        s.play(m.FadeOut(target, targetName, attempt, attemptName));
        s.play(m.LaggedStart(...checks.split().map((c) => m.FadeIn(c, { shift: m.mul(m.UP, 0.3) })), { lagRatio: 0.4 }));
      }),
      say`Each weight then moves a little, in the direction that makes the error smaller.`,
      show`the four boxes shrink a little, one after the other``50%`((s) => {
        s.play(m.LaggedStart(...checks.split().map((c) => c.animate.scale(0.9)), { lagRatio: 0.25 }));
      }),

      paragraph`The sound is compared through windows of three lengths.`({
        sources: ["../src/aula_voice/pretrain.py", "../docs/model.md"],
      }),
      say`The sound is the hard one, so the training looks at it through three windows.`,
      show`the first half second of both waves comes in large, and three amber windows of different widths open on both``50%`((s) => {
        s.play(m.FadeOut(checks), m.FadeIn(near, nearStudent));
        s.play(m.LaggedStart(...panes.split().map((p) => m.FadeIn(p, { scale: 0.7 })), { lagRatio: 0.2 }));
      }),
      say`A short window finds when a sound changes, and a long one finds its exact pitch.`,
      show`the length of each window comes in between the waves``40%`((s) => {
        s.play(m.FadeIn(times));
      }),

      paragraph`Eight critics learn to tell the student from the teacher.`({
        sources: ["../src/aula_voice/pretrain.py", "../src/aula_voice/losses.py"],
      }),
      say`After these measures, there are eight critics.`,
      show`the windows leave, and a row of eight pink circles comes in between the two waves``50%`((s) => {
        s.play(m.FadeOut(panes, times), m.FadeOut(near, nearStudent), m.FadeIn(far, farStudent));
        s.play(m.FadeIn(real, made), m.LaggedStart(...critics.split().map((c) => m.FadeIn(c, { scale: 0.5 })), { lagRatio: 0.15 }));
      }),
      say`They are small networks that learn to tell the student from the teacher.`,
      show`lines go from both waves to the circles, and the circles light up``50%`((s) => {
        const links = m.VGroup(
          ...critics.split().flatMap((c) => {
            const [x] = c.getCenter();
            return [
              m.Line([x, 0.95], [x, 0.65], { color: DIM, strokeWidth: 4 }),
              m.Line([x, -0.65], [x, -0.25], { color: DIM, strokeWidth: 4 }),
            ];
          }),
        );
        s.play(m.FadeIn(links), critics.animate.setFill(NOISE, { opacity: 0.8 }));
      }),
      say`The student learns to fool them, and that contest teaches it the fine detail.`,
      show`the circles go dark again, one by one``50%`((s) => {
        s.play(m.LaggedStart(...critics.split().map((c) => c.animate.setFill(NOISE, { opacity: 0.1 })), { lagRatio: 0.25 }));
      }),
    ];
  },
});
