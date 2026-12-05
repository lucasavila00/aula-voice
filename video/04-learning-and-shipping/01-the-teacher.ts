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
    gotSymbols[2]!.scale(1.8); // ɒ reads small otherwise and can look like Latin p
    gotSymbols[4]!.scale(2.5);
    const zoomOrigin: m.Point = [frameX(durBox, KOKORO, GOT_START), (durBox.top + durBox.bottom) / 2];
    const zoomShift: m.Point = [durBox.left - zoomOrigin[0], 0];
    const zoom = KOKORO / GOT_FRAMES;
    const centers = gotBoxes.submobjects.map((b) => b.getCenter());
    const dEnters = m.Text("d", { fontSize: 40, color: INK }).moveTo([centers[4]![0], centers[4]![1]]);
    let gotWord: m.Mobject;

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
      paragraph`The student — the model aula uses — learns from a teacher model, Kokoro: from its audio, a duration for each token (one sound, mark or space of the text), and the pitch, voicing and energy of that audio. Tracker names and licenses live in the docs.`({
        sources: [
          "04-learning-and-shipping/notes.md",
          "../docs/model.md",
          "../README.md",
        ],
      }),
      say`The student — the model aula uses — learns from a teacher, not from people: a model called Kokoro.`,
      show`Below the heading, at the top, two boxes appear with a wide gap between them: Kokoro on the left, student on the right. Texts on screen: 2.``25%`((s) => {
        s.play(m.FadeIn(kokoroBox, kokoroTitle, studentBox, studentTitle));
      }),
      say`Kokoro gives it audio, and a duration for each token — each sound, mark or space. For one sentence: We walked along the river until it got dark.`,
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

      paragraph`Kokoro's raw duration windows are one token late against its audio: the window of a token holds the sound of the next token. That is a property of the teacher's duration labels, not of its wave. The student trains on corrected own-sound windows.`({
        sources: ["04-learning-and-shipping/notes.md", "../docs/model.md"],
      }),
      say`Take the word got. Each token has a window of frames.`,
      show`The brace, the arrow, the wave row, the Kokoro and student boxes, and the row names leave. The token strip stays and zooms in on the tokens of got and its two spaces; the other boxes slide off the edges, and the five boxes fill the width. Each box gets its IPA symbol: a dot, ɡ, ɒ, t and a dot. A note above reads got. The two dots and the vowel are drawn larger so they read at 480p. Texts on screen: 6.``40%`((s) => {
        s.play(
          m.FadeOut(
            brace,
            braceArrow,
            wave1,
            audioName1,
            durationsName,
            kokoroBox,
            kokoroTitle,
            studentBox,
            studentTitle,
          ),
        );
        s.play(
          stripLeft.animate.stretchAboutPoint(zoom, 0, zoomOrigin).shift(zoomShift),
          stripRight.animate.stretchAboutPoint(zoom, 0, zoomOrigin).shift(zoomShift),
          m.Transform(stripGot.submobjects[0]!, gotBoxes),
        );
        s.remove(stripLeft, stripRight);
        gotWord = m.Text("got", { fontSize: 28, color: DIM }).moveTo([0, durBox.top + 0.55]);
        s.play(...gotSymbols.map((symbol) => m.FadeIn(symbol)), m.FadeIn(gotWord));
      }),
      say`But Kokoro's raw windows are one token late: each window holds the sound of the next token.`,
      show`Each symbol slides one box to the left, so each box now holds the symbol of the next token. The first dot fades out to the left as the others slide, and only then does the symbol d fade in at the right edge. Texts on screen: 5.``50%`((s) => {
        s.play(
          m.FadeOut(gotSymbols[0]!, { shift: [-1, 0] }),
          ...gotSymbols.slice(1).map((symbol, k) => symbol.animate.moveTo(centers[k]!)),
        );
        s.play(m.FadeIn(dEnters, { shift: [-1, 0] }));
      }),

      paragraph`Pitch labels come from Kokoro's own F0 curve on that audio. The curve feeds the student with the audio and the durations.`({
        sources: ["04-learning-and-shipping/notes.md", "../docs/model.md"],
      }),
      say`Pitch labels come from Kokoro's own F0 curve on that audio.`,
      show`The five boxes and their symbols leave. The Kokoro box returns. Out of it, Kokoro's wave grows as a green outline, named audio. Under it a pitch plot opens. Texts on screen: 5.``50%`((s) => {
        s.play(m.FadeOut(stripGot.submobjects[0]!, ...gotSymbols, dEnters, gotWord));
        s.play(m.FadeIn(kokoroBox, kokoroTitle));
        s.play(m.GrowFromPoint(wave3, kokoroOut), m.FadeIn(audioName3));
        s.play(m.FadeIn(base1, pitchName));
      }),
      say`The curve feeds the student with the audio and the durations.`,
      show`In the plot, Kokoro's own pitch curve draws in amber, with the name Kokoro beside it. A short grey line runs from the end of the curve to the gutter, where an arrow turns up into the student box. Texts on screen: 6.``40%`((s) => {
        s.play(m.Create(amber1), m.FadeIn(kokoroName));
        s.play(m.Create(lead));
        s.play(m.GrowArrow(arrow4));
      }),

      paragraph`Here is Kokoro's pitch for the sentence, and the student's own pitch on the same words.`({
        sources: ["04-learning-and-shipping/notes.md", "../docs/model.md", "../src/aula_voice/samples.py"],
      }),
      say`Here is Kokoro's pitch for the sentence.`,
      show`The line and the arrow, the student box, and the Kokoro box leave. Kokoro's wave and its name leave with them. The amber pitch plot moves up and becomes the top of two pitch rows. Texts on screen: 4.``40%`((s) => {
        s.play(m.FadeOut(lead, arrow4, studentBox, studentTitle, kokoroBox, kokoroTitle, wave3, audioName3));
        s.play(
          m.Transform(amber1, amber4),
          m.Transform(base1, base4),
          pitchName.animate.moveTo([NAME_X, 0.9], { alignedEdge: m.LEFT }),
          kokoroName.animate.moveTo([NAME_X, 1.9], { alignedEdge: m.LEFT }),
        );
      }),
      say`Here is the student on the same words.`,
      show`The second row grows with the name student, and its pitch curve draws in amber. Texts on screen: 6.``40%`((s) => {
        s.play(m.FadeIn(baseRow2, studentName));
        s.play(m.Create(studentCurve));
      }),
      say`Here is the student sample.`,
      embed`the file teacher-run1.wav plays, 2.9 seconds: the current student sample for the same sentence. The picture holds. It has no wave. The newest row is the second row, under Kokoro's pitch curve`("samples/teacher-run1.wav"),
    ];
  },
});
