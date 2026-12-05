import { defineChapter, embed, m, pronounce, say, show } from "@beff/aula";

import {
  baseline,
  DIM,
  FAINT,
  frames,
  frameX,
  hzY,
  INK,
  LABEL,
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
const run1 = sample("teacher-run1");
const run2 = sample("teacher-run2");
/** Kokoro's sentence has 222 frames; the student's plans have 227. */
const KOKORO = frames(T);
const AXIS = frames(run1);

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
  metaphor: "a student who learns from a teacher, with a note-taker between them whose notes can differ from the teacher's work.",
  rows: () => {
    // The two boxes of the chapter.
    const kokoroBox = structureBox(-5.4, 2.55, 2.9, 1.1);
    const kokoroTitle = m.Text("Kokoro v1.0", { fontSize: 30, color: INK }).moveTo([-5.4, 2.55]);
    const voiceTag = m.Text("bf_emma", { fontSize: 24, color: DIM }).moveTo([-3.7, 2.8], { alignedEdge: m.LEFT });
    const licenseTag = m.Text("Apache-2.0", { fontSize: 24, color: DIM }).moveTo([-3.7, 2.3], { alignedEdge: m.LEFT });
    const studentBox = structureBox(5.9, 2.55, 2.0, 1.1);
    const studentTitle = m.Text("student", { fontSize: 28, color: INK }).moveTo([5.9, 2.55]);
    const runName = m.Text("run 1", { fontSize: 24, color: DIM }).moveTo([5.9, 2.2]);
    const runName4 = m.Text("run 4", { fontSize: 24, color: DIM }).moveTo([5.9, 2.2]);
    const kokoroOut: m.Point = [-5.4, 2.0];

    // Paragraph 1: Kokoro's wave and token strip.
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

    // Paragraph 2: the zoom on "got". The five boxes are built alone, so their starts are shifted.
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

    // Paragraph 3: the pitch plots under Kokoro's wave.
    const wave3 = waveShape(T.peak, plot(1.15, 1.85), KOKORO);
    const audioName3 = name("audio", 1.5);
    const plot1 = plot(-1.0, 2.0);
    const plot2 = plot(-3.2, -0.2);
    const base1 = baseline(plot1);
    const base2 = baseline(plot2);
    const pitchName = name("pitch", -0.7, DIM);
    const kokoroName = name("Kokoro", 0.85, PITCH);
    const pyinName = name("pYIN", 0.35, LABEL);
    const rmvpeName = name("RMVPE", -1.55, LABEL);
    const amber1 = pitchCurve(T.kokoro_hz, plot1, KOKORO, PITCH, 6);
    const red1 = pitchCurve(T.pyin_hz, plot1, KOKORO, LABEL, 3.5);
    red1.setZIndex(5);
    const amber2 = pitchCurve(T.kokoro_hz, plot2, KOKORO, PITCH, 6);
    const red2 = pitchCurve(T.rmvpe_hz, plot2, KOKORO, LABEL, 3.5);
    red2.setZIndex(5);
    const amberCopy = amber1.copy();
    const baseCopy = base1.copy();
    const lastVoiced = T.kokoro_hz.length - 1 - [...T.kokoro_hz].reverse().findIndex((v) => v !== null);
    const curveEnd: m.Point = [frameX(plot1, KOKORO, lastVoiced + 0.5), hzY(plot1, T.kokoro_hz[lastVoiced]!)];
    const lead = m.Line(curveEnd, [6.65, curveEnd[1]]).setStroke(DIM, { width: 5, opacity: 1 });
    const arrow4 = m.Arrow([6.65, curveEnd[1]], [6.65, 2.0], { color: DIM, strokeWidth: 5, buff: 0 });

    const ring = (box: Box, f0: number, f1: number, hz0: number, hz1: number): m.Mobject => {
      const x0 = frameX(box, KOKORO, f0);
      const x1 = frameX(box, KOKORO, f1);
      const y0 = hzY(box, hz0) - 0.12;
      const y1 = hzY(box, hz1) + 0.12;
      return m
        .RoundedRectangle({ width: x1 - x0, height: y1 - y0, cornerRadius: 0.12 })
        .setStroke(INK, { width: 3, opacity: 0.9 })
        .setFill(INK, { opacity: 0 })
        .moveTo([(x0 + x1) / 2, (y0 + y1) / 2]);
    };
    const pyinRing = ring(plot1, 152.5, 161, 86, 161);
    const rmvpeRing = ring(plot2, 151.5, 156.5, 141, 200);

    // Paragraph 4: three pitch rows on one axis of 227 frames.
    const wave4 = waveShape(T.peak, plot(2.35, 3.05), AXIS);
    wave4.setZIndex(-0.5);
    const kokoroAudioName = name("Kokoro audio", 2.7, INK, 22);
    const row1 = plot(0.6, 3.0);
    const row2 = plot(-1.25, 1.15);
    const row3 = plot(-3.1, -0.7);
    const amber4 = pitchCurve(T.kokoro_hz, row1, AXIS, PITCH, 6);
    const base4 = baseline(row1);
    const baseRow2 = baseline(row2);
    const baseRow3 = baseline(row3);
    const run1Curve = pitchCurve(run1.hz, row2, AXIS, PITCH, 6);
    const run2Curve = pitchCurve(run2.hz, row3, AXIS, PITCH, 6);
    const run1Name = name("run 1", 0.3, INK);
    const run1Source = name("pYIN", -0.2, DIM, 24);
    const run2Name = name("run 2", -1.6, INK);
    const run2Source = name("RMVPE", -2.1, DIM, 24);
    const tintLeft = frameX(row1, AXIS, 154);
    const tintRight = frameX(row1, AXIS, 161);
    const tintTop = 3.05;
    const tintBottom = row1.bottom - 0.05;
    const tint = m
      .Rectangle({ width: tintRight - tintLeft, height: tintTop - tintBottom })
      .setStroke(DIM, { width: 0 })
      .setFill(DIM, { opacity: 0.3 })
      .moveTo([(tintLeft + tintRight) / 2, (tintTop + tintBottom) / 2]);
    tint.setZIndex(-1);

    return [
      paragraph`Each training of the student is a run; the student of this video is run 1, at 300,000 training steps. In run 1 the student learns from another model, Kokoro: from its audio and a duration for each token, and it learns the pitch, voicing and energy of that audio.`({
        sources: [
          "01-how-speech-is-made/notes.md",
          "../docs/model.md",
          "../README.md",
          "../src/aula_voice/data/kokoro.py",
          "../src/aula_voice/samples.py",
        ],
      }),
      say`The student learns from a teacher, not from people: a model called Kokoro. Its voice is ${pronounce("bf_emma", { say: "B F Emma" })}, and its license is Apache two point oh.`,
      show`Below the heading, at the top, two boxes appear with a wide gap between them: the box Kokoro v1.0 on the left, with bf_emma and Apache-2.0 beside it, and the box student on the right. Texts on screen: 4.``25%`((s) => {
        s.play(m.FadeIn(kokoroBox, kokoroTitle, voiceTag, licenseTag, studentBox, studentTitle));
      }),
      say`Each training is a run. This video shows run 1, at three hundred thousand training steps.`,
      show`The name run 1 appears under the student box. Texts on screen: 5.``25%`((s) => {
        s.play(studentTitle.animate.shift([0, 0.25]), m.FadeIn(runName));
      }),
      say`Kokoro gives it audio, and a duration for each token. For one sentence: We walked along the river until it got dark.`,
      show`Two rows come out of the Kokoro box and fill the width below it, the wave first and then the strip, each with a short name at its left: Kokoro's wave as a green outline, named audio, and Kokoro's token strip as violet boxes with no symbols in them, named durations. Both are real data of the sentence. Texts on screen: 7.``75%`((s) => {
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
      show`A brace closes the two rows at their right end. An arrow goes from the brace up into the student box. Texts on screen: 7.``40%`((s) => {
        s.play(m.FadeIn(brace));
        s.play(m.GrowArrow(braceArrow));
      }),

      paragraph`Kokoro's duration windows are one token late: the window of a token holds the sound of the next token. aula voice measured this against the voicing of RMVPE, a pitch tracker.`({
        sources: ["01-how-speech-is-made/notes.md", "../src/aula_voice/data/phonevoice.py", "../docs/model.md"],
      }),
      say`Take the word got. Each token has a window of frames.`,
      show`The brace, the arrow, the wave row, the two row names and the two small labels beside the Kokoro box leave. The token strip stays: it is Kokoro's whole strip of 49 boxes, 222 frames, with no symbols. It zooms in on frames 120 to 138, the tokens of got and its two spaces; the other 44 boxes slide off the left and right edges of the screen, and the five boxes keep the strip's height and fill the width, as wide as their windows. Build detail: tokenStrip places boxes by token.start, so a five-box strip built alone takes the five tokens with starts shifted by -120 and total = 18, and replaces the whole strip. Each box has the symbol of its token inside, as the kit's token strip draws it, at font size 40: a dot for a space, ɡ, ɒ, t and a dot for a space. The symbols are real IPA text. The two dots are drawn at 2.5 times the symbol size so that they read as a mark at 480p. Texts on screen: 8.``40%`((s) => {
        s.play(m.FadeOut(brace, braceArrow, wave1, audioName1, durationsName, voiceTag, licenseTag));
        s.play(
          stripLeft.animate.stretchAboutPoint(zoom, 0, zoomOrigin).shift(zoomShift),
          stripRight.animate.stretchAboutPoint(zoom, 0, zoomOrigin).shift(zoomShift),
          m.Transform(stripGot.submobjects[0]!, gotBoxes),
        );
        s.remove(stripLeft, stripRight);
        s.play(...gotSymbols.map((symbol) => m.FadeIn(symbol)));
      }),
      say`But aula voice measured that Kokoro is one token late: each window holds the sound of the next token.`,
      show`Each symbol slides one box to the left, so each box now holds the symbol of the next token. The first dot fades out to the left as the others slide, and only then does the symbol d fade in at the right edge, so the dot and d are never on screen together. Texts on screen: 8, then 8.``50%`((s) => {
        s.play(
          m.FadeOut(gotSymbols[0]!, { shift: [-1, 0] }),
          ...gotSymbols.slice(1).map((symbol, k) => symbol.animate.moveTo(centers[k]!)),
        );
        s.play(m.FadeIn(dEnters, { shift: [-1, 0] }));
      }),

      paragraph`In run 1 a pitch tracker, pYIN, measured a pitch curve on Kokoro's audio; against Kokoro's own pitch curve, pYIN has gaps and its last stretch ends before Kokoro's, and RMVPE, the tracker of run 2, jumps above it at its last frame and then stops; run 4 learns from Kokoro's own curve and uses no tracker.`({
        sources: [
          "01-how-speech-is-made/notes.md",
          "../docs/model.md",
          "../src/aula_voice/data/prosody.py",
          "../src/aula_voice/data/kokoro.py",
          "../src/aula_voice/samples.py",
          "../src/aula_voice/listen.py",
        ],
      }),
      say`In run 1, a tracker called pYIN measured the pitch on Kokoro's audio.`,
      show`The five boxes and their symbols leave. Out of the Kokoro box, Kokoro's wave grows as a green outline across the width, named audio. Under it a pitch plot opens with its axis name pitch, and a red curve, the curve that pYIN measured, draws in it with the name pYIN beside it. Texts on screen: 6.``40%`((s) => {
        s.play(
          m.FadeOut(stripGot.submobjects[0]!, ...gotSymbols, dEnters),
          m.GrowFromPoint(wave3, kokoroOut),
          m.FadeIn(audioName3),
        );
        s.play(m.FadeIn(base1, pitchName));
        s.play(m.Create(red1), m.FadeIn(pyinName));
      }),
      say`Here is Kokoro's own pitch curve, in amber.`,
      show`In the same plot, behind the red curve, Kokoro's own pitch curve draws in amber, with the name Kokoro beside it. Texts on screen: 7.``40%`((s) => {
        s.play(m.Create(amber1), m.FadeIn(kokoroName));
      }),
      say`The red curve has gaps.`,
      say`Its last stretch ends a tenth of a second before Kokoro's.`,
      show`On the second sentence, a thin grey-white ring, a rounded rectangle with no fill and no text, draws around the end of the plot's amber curve, frames 153 to 160, where the amber curve runs on and the red curve has already ended. Texts on screen: 7.``40%`((s) => {
        s.play(m.Create(pyinRing));
      }),
      say`RMVPE is another tracker. It jumps above Kokoro's curve, then stops.`,
      show`Under the first plot, a copy of the amber curve grows into a second plot. A red curve, the curve that RMVPE measured, draws in it with the name RMVPE beside it: it follows the amber curve, has gaps in the middle, jumps above the amber curve at its last frame, and ends. The ring of the pYIN end leaves as the second plot starts, and once the red curve is drawn a second thin grey-white ring, with no text, closes around the jump (frames 152 to 156, from 141 to 200 Hz) and stays until the next move. The second plot has no axis name pitch on purpose: the first plot's name serves both. Texts on screen: 8.``40%`((s) => {
        s.play(m.FadeOut(pyinRing));
        s.add(amberCopy, baseCopy);
        s.play(m.Transform(amberCopy, amber2), m.Transform(baseCopy, base2));
        s.play(m.Create(red2), m.FadeIn(rmvpeName));
        s.play(m.Create(rmvpeRing));
      }),
      say`Run 4 learns from Kokoro's own curve instead. No tracker.`,
      show`The red curves, the second plot and their names leave. The amber pitch curve stays, and a short grey line runs from the end of the amber curve (frame 160) right to the gutter, where an arrow turns up into the student box, so the arrow does not cross the wave row. As the arrow arrives, the name under the student box changes from run 1 to run 4. Texts on screen: 6.``40%`((s) => {
        s.play(m.FadeOut(red1, red2, amberCopy, baseCopy, pyinName, rmvpeName, rmvpeRing));
        s.play(m.Create(lead));
        s.play(m.GrowArrow(arrow4), m.Transform(runName, runName4));
      }),

      paragraph`The pitch curves of run 1 (pYIN) and of run 2 (RMVPE, a local checkpoint of 100,000 steps) have gaps too, where their voicing is off; Kokoro's own curve keeps going where the wave is almost flat; run 5 keeps Kokoro's pitch and takes the voicing from the sounds of the tokens.`({
        sources: [
          "01-how-speech-is-made/notes.md",
          "../docs/model.md",
          "../src/aula_voice/data/phonevoice.py",
          "../src/aula_voice/listen.py",
        ],
      }),
      say`Here are run 1, from pYIN, and run 2, from RMVPE.`,
      show`The line and the arrow, the student box with run 4, and the Kokoro box leave first, and the Kokoro box is gone before anything moves. Kokoro's wave and its name audio leave with the box it came out of: from here to the run 2 sample, no wave is on screen, so no wave can be taken for the sample that plays. Then plot 1 moves up into the space the Kokoro box left, and shrinks to the top of three pitch rows; the time axis of the plot moves from 222 to 227 frames, so Kokoro's curve is rebuilt with total = 227 and is about 2% narrower. Row 2 grows from a baseline() rule in the space the RMVPE plot left, and as it grows the name of the row comes in with it: run 1 with pYIN under it, so the name is there before the curve draws. Row 3 is not drawn yet: it comes with the run 2 curve. All rows share this axis, so a frame has the same width everywhere, and each curve keeps its own timing. Texts on screen: 2, then 4.``40%`((s) => {
        s.play(m.FadeOut(lead, arrow4, studentBox, studentTitle, runName, kokoroBox, kokoroTitle, wave3, audioName3));
        s.play(
          m.Transform(amber1, amber4),
          m.Transform(base1, base4),
          pitchName.animate.moveTo([NAME_X, 0.9], { alignedEdge: m.LEFT }),
          kokoroName.animate.moveTo([NAME_X, 1.9], { alignedEdge: m.LEFT }),
        );
        s.play(m.FadeIn(baseRow2, run1Name, run1Source));
      }),
      say`Run 1 has gaps too, where its voicing is off.`,
      show`In the second row, the pitch curve of run 1 draws in amber, next to its names. Texts on screen: 4.``40%`((s) => {
        s.play(m.Create(run1Curve));
      }),
      say`Here is the run 1 sample.`,
      embed`the file teacher-run1.wav plays, 2.9 seconds: the sample of run 1 for the same sentence. The picture holds. It has no wave. The newest row is the second row, the pitch curve of run 1, under Kokoro's pitch curve; the third row is not drawn yet`("samples/teacher-run1.wav"),
      say`Run 2 has gaps too. It is a local checkpoint of one hundred thousand steps.`,
      show`The third row grows from a baseline() rule, with the names of run 2 and RMVPE beside it, and the pitch curve of run 2 draws in it in amber. Run 2 is a local checkpoint of 100,000 steps, not a release; run 1 is 300,000 steps, said earlier in the chapter. Texts on screen: 6.``40%`((s) => {
        s.play(m.FadeIn(baseRow3, run2Name, run2Source));
        s.play(m.Create(run2Curve));
      }),
      say`Here is the run 2 sample.`,
      embed`the file teacher-run2.wav plays, 2.9 seconds: the sample of run 2 for the same sentence. The picture holds. It has no wave. The newest row is the third row, the pitch curve of run 2, under the curve of run 1 and Kokoro's pitch curve`("samples/teacher-run2.wav"),
      say`Kokoro's own curve keeps going where its wave is almost flat. Run 5 keeps Kokoro's pitch, and takes the voicing from the sounds of the tokens instead.`,
      show`Kokoro's wave comes back at the top, as a green outline, named Kokoro audio (the wave of the teacher, on the axis of 227 frames, as before the rows of the runs). A thin tint covers the last frames of Kokoro's curve, 154 to 160 (about 3% of the width, where the wave peak is 0.03 or less), behind the wave and row 1 only, with no text: in rows 2 and 3 these frames are student timing. The tint appears on this sentence, which names the flat wave. Kokoro's dip near frame 29, at the k of walked, is real data: the kit draws the 11 Hz value there on the 60 Hz floor of the axis, so it is a real plunge of the curve and not a mistake of the drawing; it is not marked. Texts on screen: 7.``12%`((s) => {
        s.play(m.FadeIn(wave4, kokoroAudioName), m.FadeIn(tint));
      }),
    ];
  },
});
