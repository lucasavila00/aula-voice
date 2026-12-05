import { defineChapter, embed, m, say, show } from "@beff/aula";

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

const T = teacher();
const run6 = sample("teacher-run1");
const run1 = sample("teacher-run2");
const KOKORO = frames(T);
const AXIS = frames(run6);

const LEFT = -5.1;
const RIGHT = 5.8;
const NAME_X = -6.9;

const plot = (bottom: number, top: number): Box => ({ left: LEFT, right: RIGHT, bottom, top });

const name = (text: string, y: number, color: m.Color = INK, fontSize = 26): m.Mobject =>
  m.Text(text, { fontSize, color }).moveTo([NAME_X, y], { alignedEdge: m.LEFT });

const structureBox = (cx: number, cy: number, width: number, height: number): m.Mobject =>
  m
    .Rectangle({ width, height })
    .setStroke(DIM, { width: 3, opacity: 1 })
    .setFill(FAINT, { opacity: 0.35 })
    .moveTo([cx, cy]);

/** The first token of "got" and its two spaces: frames 120 to 138 of Kokoro's sentence. */
const GOT_START = 120;
const GOT_FRAMES = 18;
const FIRST = T.tokens.findIndex((t) => t.start === GOT_START);
const GOT = T.tokens.slice(FIRST, FIRST + 5);

export default defineChapter({
  heading: "The teacher",
  metaphor:
    "a student who learns from a teacher: the teacher's audio, token lengths, and the pitch of that audio.",
  rows: () => {
    const kokoroBox = structureBox(-5.4, 2.55, 2.9, 1.1);
    const kokoroTitle = m.Text("Kokoro", { fontSize: 30, color: INK }).moveTo([-5.4, 2.55]);
    const studentBox = structureBox(5.9, 2.55, 2.0, 1.1);
    const studentTitle = m.Text("student", { fontSize: 28, color: INK }).moveTo([5.9, 2.55]);
    const runName = m.Text("this release", { fontSize: 22, color: DIM }).moveTo([5.9, 2.05]);
    const kokoroOut: m.Point = [-5.4, 2.0];

    const waveBox1 = plot(0.2, 1.7);
    const durBox = plot(-1.5, -0.3);
    const wave1 = waveShape(T.peak, waveBox1, KOKORO);
    const stripLeft = tokenStrip(T.tokens.slice(0, FIRST), durBox, KOKORO, { symbols: false });
    const stripGot = tokenStrip(GOT, durBox, KOKORO, { symbols: false });
    const stripRight = tokenStrip(T.tokens.slice(FIRST + 5), durBox, KOKORO, { symbols: false });
    const audioName1 = name("audio", 0.95);
    const durationsName = name("durations", -0.9);
    const brace = m.Brace(m.VGroup(wave1.copy(), stripLeft.copy(), stripGot.copy(), stripRight.copy()), m.RIGHT, {
      color: DIM,
    });
    const braceArrow = m.Arrow(brace.getTip(), [6.65, 2.0], { color: DIM, strokeWidth: 5, buff: 0.05 });

    const gotAlone = tokenStrip(
      GOT.map((t) => ({ ...t, start: t.start - GOT_START })),
      durBox,
      GOT_FRAMES,
      { symbols: true, fontSize: 40 },
    );
    const gotBoxes = gotAlone.submobjects[0]!;
    const gotSymbols = gotAlone.submobjects[1]!.submobjects;
    gotSymbols[0]!.scale(2.5);
    gotSymbols[4]!.scale(2.5);
    const zoomOrigin: m.Point = [frameX(durBox, KOKORO, GOT_START), (durBox.top + durBox.bottom) / 2];
    const zoomShift: m.Point = [durBox.left - zoomOrigin[0], 0];
    const zoom = KOKORO / GOT_FRAMES;
    const centers = gotBoxes.submobjects.map((b) => b.getCenter());
    const dEnters = m.Text("d", { fontSize: 40, color: INK }).moveTo([centers[4]![0], centers[4]![1]]);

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
    const row2 = plot(-1.25, 1.15);
    const row3 = plot(-3.1, -0.7);
    const amber4 = pitchCurve(T.kokoro_hz, row1, AXIS, PITCH, 6);
    const base4 = baseline(row1);
    const baseRow2 = baseline(row2);
    const baseRow3 = baseline(row3);
    const run1Curve = pitchCurve(run1.hz, row2, AXIS, PITCH, 6);
    const run6Curve = pitchCurve(run6.hz, row3, AXIS, PITCH, 6);
    const run1Name = name("earlier run", 0.3, INK);
    const run6Name = name("this release", -1.6, INK);

    return [
      paragraph`The student learns from a teacher model, Kokoro: from its audio, a duration for each token, and the pitch, voicing and energy of that audio. This video's student is the release. Tracker names, licenses and run inventories live in the docs.`({
        sources: [
          "03-learning-and-shipping/notes.md",
          "../docs/arch/run-6-arm-23.md",
          "../docs/adr/001-run-6-narrator-head.md",
          "../docs/model.md",
          "../README.md",
        ],
      }),
      say`The student learns from a teacher, not from people: a model called Kokoro.`,
      show`Below the heading, at the top, two boxes appear with a wide gap between them: Kokoro on the left, student on the right. Texts on screen: 2.``25%`((s) => {
        s.play(m.FadeIn(kokoroBox, kokoroTitle, studentBox, studentTitle));
      }),
      say`This video shows the release that ships.`,
      show`The name this release appears under the student box. Texts on screen: 3.``25%`((s) => {
        s.play(studentTitle.animate.shift([0, 0.25]), m.FadeIn(runName));
      }),
      say`Kokoro gives it audio, and a duration for each token. For one sentence: We walked along the river until it got dark.`,
      show`Two rows come out of the Kokoro box: Kokoro's wave as a green outline, named audio, and Kokoro's token strip as violet boxes with no symbols, named durations. Texts on screen: 6.``75%`((s) => {
        s.play(m.GrowFromPoint(wave1, kokoroOut), m.FadeIn(audioName1), { runTime: 2 });
        s.play(
          m.GrowFromPoint(stripLeft, kokoroOut),
          m.GrowFromPoint(stripGot, kokoroOut),
          m.GrowFromPoint(stripRight, kokoroOut),
          m.FadeIn(durationsName),
          { runTime: 2 },
        );
      }),
      say`Here is the Kokoro sample.`,
      embed`the file teacher-kokoro.wav plays, 2.8 seconds: the sample of Kokoro for the sentence. The picture holds, with Kokoro's wave at the top, named audio, and Kokoro's token strip under it`("samples/teacher-kokoro.wav"),
      say`The student learns to copy both, and the pitch, voicing and energy of the audio.`,
      show`A brace closes the two rows at their right end. An arrow goes from the brace up into the student box. Texts on screen: 6.``40%`((s) => {
        s.play(m.FadeIn(brace));
        s.play(m.GrowArrow(braceArrow));
      }),

      paragraph`Kokoro's duration windows are one token late: the window of a token holds the sound of the next token. Training later fixes that; the next chapter covers the own-sound labels.`({
        sources: ["03-learning-and-shipping/notes.md", "../docs/model.md"],
      }),
      say`Take the word got. Each token has a window of frames.`,
      show`The brace, the arrow, the wave row and the two row names leave. The token strip stays and zooms in on the tokens of got and its two spaces; the other boxes slide off the edges, and the five boxes fill the width. Each box gets its IPA symbol: a dot, ɡ, ɒ, t and a dot. The two dots are drawn larger so they read at 480p. Texts on screen: 5.``40%`((s) => {
        s.play(m.FadeOut(brace, braceArrow, wave1, audioName1, durationsName));
        s.play(
          stripLeft.animate.stretchAboutPoint(zoom, 0, zoomOrigin).shift(zoomShift),
          stripRight.animate.stretchAboutPoint(zoom, 0, zoomOrigin).shift(zoomShift),
          m.Transform(stripGot.submobjects[0]!, gotBoxes),
        );
        s.remove(stripLeft, stripRight);
        s.play(...gotSymbols.map((symbol) => m.FadeIn(symbol)));
      }),
      say`But Kokoro is one token late: each window holds the sound of the next token.`,
      show`Each symbol slides one box to the left, so each box now holds the symbol of the next token. The first dot fades out to the left as the others slide, and only then does the symbol d fade in at the right edge. Texts on screen: 5.``50%`((s) => {
        s.play(
          m.FadeOut(gotSymbols[0]!, { shift: [-1, 0] }),
          ...gotSymbols.slice(1).map((symbol, k) => symbol.animate.moveTo(centers[k]!)),
        );
        s.play(m.FadeIn(dEnters, { shift: [-1, 0] }));
      }),

      paragraph`Early runs labelled pitch with a tracker on Kokoro's audio. This release uses Kokoro's own pitch curve instead. Tracker pathology lives in the docs.`({
        sources: [
          "03-learning-and-shipping/notes.md",
          "../docs/model.md",
          "../docs/adr/001-run-6-narrator-head.md",
        ],
      }),
      say`Early runs labelled pitch with a tracker on Kokoro's audio.`,
      show`The five boxes and their symbols leave. Out of the Kokoro box, Kokoro's wave grows as a green outline, named audio. Under it a pitch plot opens. Texts on screen: 4.``40%`((s) => {
        s.play(
          m.FadeOut(stripGot.submobjects[0]!, ...gotSymbols, dEnters),
          m.GrowFromPoint(wave3, kokoroOut),
          m.FadeIn(audioName3),
        );
        s.play(m.FadeIn(base1, pitchName));
      }),
      say`This release uses Kokoro's own pitch curve instead.`,
      show`In the plot, Kokoro's own pitch curve draws in amber, with the name Kokoro beside it. A short grey line runs from the end of the curve to the gutter, where an arrow turns up into the student box. Texts on screen: 6.``40%`((s) => {
        s.play(m.Create(amber1), m.FadeIn(kokoroName));
        s.play(m.Create(lead));
        s.play(m.GrowArrow(arrow4));
      }),

      paragraph`An earlier run learned from tracker labels; this release learned from Kokoro's own curve. Hear both against the teacher.`({
        sources: [
          "03-learning-and-shipping/notes.md",
          "../docs/model.md",
          "../src/aula_voice/samples.py",
        ],
      }),
      say`Here is an earlier run, from tracker labels.`,
      show`The line and the arrow, the student box, and the Kokoro box leave. Kokoro's wave and its name leave with them. The amber pitch plot moves up and becomes the top of three pitch rows. Row 2 grows with the name earlier run, and its pitch curve draws in amber. Texts on screen: 5.``40%`((s) => {
        s.play(m.FadeOut(lead, arrow4, studentBox, studentTitle, runName, kokoroBox, kokoroTitle, wave3, audioName3));
        s.play(
          m.Transform(amber1, amber4),
          m.Transform(base1, base4),
          pitchName.animate.moveTo([NAME_X, 0.9], { alignedEdge: m.LEFT }),
          kokoroName.animate.moveTo([NAME_X, 1.9], { alignedEdge: m.LEFT }),
        );
        s.play(m.FadeIn(baseRow2, run1Name));
        s.play(m.Create(run1Curve));
      }),
      say`Here is that earlier sample.`,
      embed`the file teacher-run2.wav plays, 2.9 seconds: the sample of an earlier run for the same sentence. The picture holds. It has no wave. The newest row is the second row, under Kokoro's pitch curve; the third row is not drawn yet`("samples/teacher-run2.wav"),
      say`Here is this release.`,
      show`The third row grows with the name this release, and its pitch curve draws in amber. Texts on screen: 7.``40%`((s) => {
        s.play(m.FadeIn(baseRow3, run6Name));
        s.play(m.Create(run6Curve));
      }),
      say`Here is the release sample.`,
      embed`the file teacher-run1.wav plays, 2.9 seconds: the sample of this release for the same sentence. The picture holds. It has no wave. The newest row is the third row, under the earlier run and Kokoro's pitch curve`("samples/teacher-run1.wav"),
    ];
  },
});
