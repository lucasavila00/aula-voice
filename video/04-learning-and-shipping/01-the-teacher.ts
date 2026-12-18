import { AulaChapter, embed, m, say, show } from "@beff/aula";

import {
  baseline,
  DIM,
  FAINT,
  frames,
  frameX,
  hzY,
  INK,
  paragraph,
  PITCH,
  pitchCurve,
  sample,
  teacher,
  tokenStrip,
  waveShape,
  type Box,
} from "./kit.ts";
import teacherKokoroWav from "./samples/teacher-kokoro.wav";
import teacherRun1Wav from "./samples/teacher-run1.wav";

const T = teacher();
const run6 = sample("teacher-run1");
const KOKORO = frames(T);
const AXIS = frames(run6);

const LEFT = -4.85;
const RIGHT = 5.8;
const NAME_X = -6.75;

const plot = (bottom: number, top: number): Box => ({ left: LEFT, right: RIGHT, bottom, top });

const name = (text: string, y: number, color: m.Color = INK, fontSize = 28): m.Mobject =>
  m.Text(text, { fontSize, color }).moveTo([NAME_X, y], { alignedEdge: m.LEFT });

const structureBox = (cx: number, cy: number, width: number, height: number): m.Mobject =>
  m
    .Rectangle({ width, height })
    .setStroke(DIM, { width: 3, opacity: 1 })
    .setFill(FAINT, { opacity: 0.35 })
    .moveTo([cx, cy]);

export default AulaChapter({
  id: "the-teacher",
  heading: say`The teacher`,
  metaphor:
    "a student who learns from a teacher: the teacher's audio, token lengths, and the pitch of that audio.",
  camera: "off",
  timeline: () => {
    const kokoroBox = structureBox(-5.2, 2.55, 2.9, 1.1);
    const kokoroTitle = m.Text("Kokoro", { fontSize: 30, color: INK }).moveTo([-5.2, 2.55]);
    const studentBox = structureBox(5.7, 2.55, 2.0, 1.1);
    const studentTitle = m.Text("student", { fontSize: 28, color: INK }).moveTo([5.7, 2.55]);
    const kokoroOut: m.Point = [-5.2, 2.0];

    const waveBox1 = plot(0.2, 1.7);
    const durBox = plot(-1.5, -0.3);
    const wave1 = waveShape(T.peak, waveBox1, KOKORO);
    const strip = tokenStrip(T.tokens, durBox, KOKORO, { symbols: false });
    const audioName1 = name("audio", 0.95);
    const durationsName = name("durations", -0.9);
    const brace = m.Brace(m.VGroup(wave1.copy(), strip.copy()), m.RIGHT, { color: DIM });
    const braceArrow = m.Arrow(brace.getTip(), [6.65, 2.0], { color: DIM, strokeWidth: 5, buff: 0.05 });

    const wave3 = waveShape(T.peak, plot(1.15, 1.85), KOKORO);
    const audioName3 = name("audio", 1.5);
    const plot1 = plot(-1.0, 2.0);
    const base1 = baseline(plot1);
    const pitchName = name("pitch", -0.7, DIM);
    const kokoroName = name("Kokoro", 0.85, PITCH);
    const amber1 = pitchCurve(T.kokoro_hz, plot1, KOKORO, PITCH, 6);
    const lastVoiced = T.kokoro_hz.length - 1 - [...T.kokoro_hz].reverse().findIndex((v) => v !== null);
    const curveEnd: m.Point = [frameX(plot1, KOKORO, lastVoiced + 0.5), hzY(plot1, T.kokoro_hz[lastVoiced]!)];
    const lead = m.Line(curveEnd, [6.65, curveEnd[1]]).setStroke(DIM, { width: 5, opacity: 1 });
    const arrow4 = m.Arrow([6.65, curveEnd[1]], [6.65, 2.0], { color: DIM, strokeWidth: 5, buff: 0 });

    const row1 = plot(0.6, 3.0);
    const row2 = plot(-1.8, 0.6);
    const amber4 = pitchCurve(T.kokoro_hz, row1, AXIS, PITCH, 6);
    const base4 = baseline(row1);
    const baseRow2 = baseline(row2);
    const studentCurve = pitchCurve(run6.hz, row2, AXIS, PITCH, 6);
    const studentName = name("student", -0.2, INK);

    return [
      paragraph`The student — the model aula uses — learns from a teacher model, Kokoro.`({
        sources: ["04-learning-and-shipping/notes.md", "../docs/model.md", "../README.md"],
      }),
      say`The student is the model that aula uses. It does not learn from people, and its teacher is a model called Kokoro.`,
      show`Below the heading, at the top, two boxes appear with a wide gap between them: Kokoro on the left, student on the right. Texts on screen: 2.``25%`((s) => {
        s.play(m.FadeIn(kokoroBox, kokoroTitle, studentBox, studentTitle));
      }),

      paragraph`Kokoro gives the student audio and a duration for each token (one sound, mark or space of the text), for one sentence.`({
        sources: ["04-learning-and-shipping/notes.md", "../docs/model.md", "../README.md"],
      }),
      say`Kokoro gives the student audio and a duration for each token, each sound, mark or space. Here is one sentence: We walked along the river until it got dark.`,
      show`Two rows come out of the Kokoro box: Kokoro's wave as a green outline, named audio, and Kokoro's token strip as violet boxes with no symbols, named durations. Texts on screen: 6.``75%`((s) => {
        s.play(m.GrowFromPoint(wave1, kokoroOut), m.FadeIn(audioName1), { runTime: 2 });
        s.play(m.GrowFromPoint(strip, kokoroOut), m.FadeIn(durationsName), { runTime: 2 });
      }),

      paragraph`The student learns to match Kokoro's audio, its durations, and the pitch, voicing and energy of that audio.`({
        sources: ["04-learning-and-shipping/notes.md", "../docs/model.md", "../README.md"],
      }),
      say`This is Kokoro's reading of that sentence — the wave the student will try to match.`,
      embed`the file teacher-kokoro.wav plays, 2.8 seconds: the sample of Kokoro for the sentence. The picture holds, with Kokoro's wave at the top, named audio, and Kokoro's token strip under it`(teacherKokoroWav),
      say`The student learns to match that audio, those durations, and the pitch, voicing and energy of the wave.`,
      show`A brace closes the two rows at their right end. An arrow goes from the brace up into the student box. Texts on screen: 6.``40%`((s) => {
        s.play(m.FadeIn(brace));
        s.play(m.GrowArrow(braceArrow));
      }),

      paragraph`Pitch labels come from Kokoro's own F0 curve on that audio — the fundamental frequency the teacher used to drive its sine source. That curve feeds the student with the audio and the durations.`({
        sources: ["04-learning-and-shipping/notes.md", "../docs/model.md"],
      }),
      say`Pitch labels come from Kokoro's own F0 curve on that audio. F0 is the fundamental frequency, how high the voice is.`,
      show`The brace, the arrow, the wave row, the token strip, and the row names leave. The Kokoro box stays. Out of it, Kokoro's wave grows as a green outline, named audio. Under it a pitch plot opens. Texts on screen: 5.``50%`((s) => {
        s.play(m.FadeOut(brace, braceArrow, wave1, audioName1, strip, durationsName, studentBox, studentTitle));
        s.play(m.GrowFromPoint(wave3, kokoroOut), m.FadeIn(audioName3));
        s.play(m.FadeIn(base1, pitchName));
      }),
      say`That curve feeds the student with the audio and the durations.`,
      show`In the plot, Kokoro's own pitch curve draws in amber, with the name Kokoro beside it. A short grey line runs from the end of the curve to the gutter, where an arrow turns up into the student box. Texts on screen: 6.``40%`((s) => {
        s.play(m.FadeIn(studentBox, studentTitle));
        s.play(m.Create(amber1), m.FadeIn(kokoroName));
        s.play(m.Create(lead));
        s.play(m.GrowArrow(arrow4));
      }),

      paragraph`Kokoro's pitch for the sentence, and the student's own pitch on the same words.`({
        sources: ["04-learning-and-shipping/notes.md", "../docs/model.md", "../src/aula_voice/samples.py"],
      }),
      say`Kokoro's pitch for the sentence sits on the top row.`,
      show`The line and the arrow, the student box, and the Kokoro box leave. Kokoro's wave and its name leave with them. The amber pitch plot moves up and becomes the top of two pitch rows. Texts on screen: 4.``40%`((s) => {
        s.play(m.FadeOut(lead, arrow4, studentBox, studentTitle, kokoroBox, kokoroTitle, wave3, audioName3));
        s.play(
          m.Transform(amber1, amber4),
          m.Transform(base1, base4),
          pitchName.animate.moveTo([NAME_X, 0.9], { alignedEdge: m.LEFT }),
          kokoroName.animate.moveTo([NAME_X, 1.9], { alignedEdge: m.LEFT }),
        );
      }),
      say`The student's pitch for the same words draws underneath.`,
      show`The second row grows with the name student, and its pitch curve draws in amber. Texts on screen: 6.``40%`((s) => {
        s.play(m.FadeIn(baseRow2, studentName));
        s.play(m.Create(studentCurve));
      }),
      say`Compare the student's lower amber curve with Kokoro's rises and falls above it.`,
      embed`the file teacher-run1.wav plays, 2.9 seconds: the current student sample for the same sentence. The picture holds. It has no wave. The newest row is the second row, under Kokoro's pitch curve`(teacherRun1Wav),
    ];
  },
});
