import { defineChapter, m, say, show } from "@beff/aula";

import {
  baseline,
  DIM,
  ENERGY,
  energyCurve,
  FAINT,
  frames,
  INK,
  paragraph,
  PITCH,
  pitchCurve,
  sample,
  tokenStrip,
  VOICE,
  voicingBar,
  waveShape,
  type Box,
  type Token,
} from "./kit.ts";

const NAME_SIZE = 26;
/** The row of the chain: the centre height of the strip, the head's inputs and the wave. */
const Y0 = 0.4;
const STRIP = { left: -6.1, right: -2.9 };
const CURVES = { left: -2.35, right: 0.85 };
const HEAD = { x: 1.9, width: 1.0, bottom: Y0 - 1.85, top: Y0 + 1.6 };
const WAVE = { left: 2.95, right: 6.15 };
const MODEL = { x: 0.025, width: 1.4, height: 3.8, y: Y0 - 1.0 };
const ROW2 = Y0 - 2.0;

const name = (text: string, x: number, y: number, edge: m.Point = m.ORIGIN): m.Mobject =>
  m.Text(text, { fontSize: NAME_SIZE, color: INK }).moveTo([x, y], { alignedEdge: edge });

function arrow(from: m.Point, to: m.Point, color: m.Color = DIM, width = 5): m.Mobject {
  return m.Arrow(from, to, { buff: 0, color, strokeWidth: width, tipLength: width > 3 ? 0.22 : 0.16 });
}

/** A grey box with a faint fill: the head (chapter 1), the model (chapter 8) and Kokoro (chapter 7). */
function greyBox(x: number, y: number, width: number, height: number, fill: number, fillColor: m.Color = DIM): m.Mobject {
  return m
    .Rectangle({ width, height })
    .setStroke(DIM, { width: 3, opacity: 1 })
    .setFill(fillColor, { opacity: fill })
    .moveTo([x, y]);
}

/** A dashed line through `points`, with an arrowhead at its last point (it ends going up). */
function dashedFeed(points: m.Point[]): m.Mobject {
  const last = points[points.length - 1]!;
  const tipLength = 0.17;
  const stop: m.Point = [last[0], last[1] - tipLength];
  const path = [...points.slice(0, -1), stop];
  const lines = path.slice(0, -1).map((a, i) => {
    const b = path[i + 1]!;
    const length = Math.hypot(b[0] - a[0], b[1] - a[1]);
    return m.DashedLine(a, b, { numDashes: Math.max(4, Math.round(length / 0.2)) }).setStroke(DIM, { width: 3, opacity: 1 });
  });
  const tip = m.Polygon([last[0] - 0.08, last[1] - tipLength], [last[0] + 0.08, last[1] - tipLength], last).setStroke(DIM, { width: 0 }).setFill(DIM, { opacity: 1 });
  return m.VGroup(...lines, tip);
}

export default defineChapter({
  heading: "In short",
  metaphor: "a row of the objects of the video, from the tokens to the wave, each in its place in the chain.",
  rows: () => {
    const plain = sample("main-plain");
    const total = frames(plain);
    const stripBox = (y: number): Box => ({ left: STRIP.left, right: STRIP.right, bottom: y - 0.275, top: y + 0.275 });
    const waveBox = (y: number): Box => ({ left: WAVE.left, right: WAVE.right, bottom: y - 0.6, top: y + 0.6 });
    const pitchBox: Box = { ...CURVES, bottom: Y0 + 0.65, top: Y0 + 1.55 };
    const voiceBox: Box = { ...CURVES, bottom: Y0 - 0.25, top: Y0 + 0.1 };
    const energyBox: Box = { ...CURVES, bottom: Y0 - 1.75, top: Y0 - 0.95 };
    const mid = (b: Box) => (b.top + b.bottom) / 2;
    const headLeft = HEAD.x - HEAD.width / 2;
    const headMid = (HEAD.top + HEAD.bottom) / 2;
    const modelLeft = MODEL.x - MODEL.width / 2;
    const modelRight = MODEL.x + MODEL.width / 2;

    // The sentence, as three stacked lines in the strip's column.
    const stripX = (STRIP.left + STRIP.right) / 2;
    const lines = ["She keeps the", "fresh bread on", "the top shelf."].map((text, i) =>
      m.Text(text, { fontSize: 30, color: INK }).moveTo([stripX, Y0 + 0.6 - 0.6 * i]),
    );

    // The tokens: equal widths for the inner tokens (schematic), then the real lengths.
    const inner = plain.tokens.slice(1, -1);
    const first = inner[0]!.start;
    const span = inner[inner.length - 1]!.start + inner[inner.length - 1]!.frames - first;
    const equalInner: Token[] = inner.map((t, i) => ({ symbol: t.symbol, start: first + (i * span) / inner.length, frames: span / inner.length }));
    const equalTokens = [plain.tokens[0]!, ...equalInner, plain.tokens[plain.tokens.length - 1]!];
    const stripEqual = tokenStrip(equalTokens, stripBox(Y0), total, { symbols: false }).submobjects[0]!;
    const stripReal = tokenStrip(plain.tokens, stripBox(Y0), total, { symbols: false }).submobjects[0]!;
    const strip2 = tokenStrip(plain.tokens, stripBox(ROW2), total, { symbols: false }).submobjects[0]!;
    const tokensName = name("tokens", stripX, Y0 + 0.275 + 0.3);

    // The three curves, at the same scale as the strip (218 frames across 3.2 units).
    const arrowIn = arrow([STRIP.right + 0.03, Y0], [CURVES.left - 0.05, Y0]);
    const bases = m.VGroup(...[pitchBox, voiceBox, energyBox].map((b) => baseline(b)));
    const pitch = pitchCurve(plain.hz, pitchBox, total);
    const voicing = voicingBar(plain.voiced, voiceBox, total);
    const energy = energyCurve(plain.energy, energyBox, total);
    const pitchName = name("pitch", CURVES.left, pitchBox.top + 0.3, m.LEFT);
    const voicingName = name("voicing", CURVES.left, voiceBox.top + 0.25, m.LEFT);
    const energyName = name("energy", CURVES.left, energyBox.top + 0.28, m.LEFT);

    // The head, its three inputs, the dashed line of the tokens, and the wave.
    const headBox = greyBox(HEAD.x, headMid, HEAD.width, HEAD.top - HEAD.bottom, 0.25);
    const headLabel = m.Text("head", { fontSize: 22, color: INK }).moveTo([HEAD.x, headMid]);
    const feeds = m.VGroup(
      arrow([CURVES.right + 0.03, mid(pitchBox)], [headLeft, mid(pitchBox)], PITCH, 3),
      arrow([CURVES.right + 0.03, mid(voiceBox)], [headLeft, mid(voiceBox)], VOICE, 3),
      arrow([CURVES.right + 0.03, mid(energyBox)], [headLeft, mid(energyBox)], ENERGY, 3),
    );
    const routeY = Y0 - 2.1;
    const dashed = dashedFeed([
      [STRIP.right - 0.4, Y0 - 0.275],
      [STRIP.right - 0.4, routeY],
      [HEAD.x, routeY],
      [HEAD.x, HEAD.bottom],
    ]);
    const arrowOut = arrow([HEAD.x + HEAD.width / 2, Y0], [WAVE.left - 0.03, Y0]);
    const wave = waveShape(plain.peak, waveBox(Y0), total);
    const waveName = name("wave", (WAVE.left + WAVE.right) / 2, Y0 + 0.6 + 0.3);

    // The model as one box (chapter 8), with room for a second row under the first.
    const modelBox = greyBox(MODEL.x, MODEL.y, MODEL.width, MODEL.height, 0.15);
    const modelLabel = m.Text("model", { fontSize: NAME_SIZE, color: INK }).moveTo([MODEL.x, MODEL.y]);
    const arrowInLong = arrow([STRIP.right + 0.03, Y0], [modelLeft, Y0]);
    const arrowOutLong = arrow([modelRight, Y0], [WAVE.left - 0.03, Y0]);

    // Kokoro, the teacher (chapter 7's look), above the model box.
    const kokoroY = Y0 + 1.9;
    const kokoroBox = greyBox(MODEL.x, kokoroY, 2.0, 0.8, 0.35, FAINT);
    const kokoroTitle = m.Text("Kokoro", { fontSize: 30, color: INK }).moveTo([MODEL.x, kokoroY]);
    const kokoroArrow = arrow([MODEL.x, kokoroY - 0.4], [MODEL.x, MODEL.y + MODEL.height / 2]);

    // The replay of chapter 8: the same tokens, a second row.
    const arrowIn2 = arrow([STRIP.right + 0.03, ROW2], [modelLeft, ROW2]);
    const arrowOut2 = arrow([modelRight, ROW2], [WAVE.left - 0.03, ROW2]);
    const wave2 = waveShape(plain.peak, waveBox(ROW2), total);

    // The end: the box shrinks around the row.
    const shortBox = greyBox(MODEL.x, Y0, MODEL.width, 1.6, 0.15);
    return [
    paragraph`The text becomes tokens. The model takes the token ids, a voice id and speed. A text encoder embeds the tokens with the voice. The duration predictor gives each token a whole number of frames.`({
      sources: [
        "01-how-speech-is-made/notes.md",
        "../src/aula_voice/text.py",
        "../src/aula_voice/model.py",
        "../src/aula_voice/config.py",
      ],
    }),
    say`Here is the video in short. First, the text.`,
      show`Layout of the chapter. The metaphor is a row of the objects, in the order that the video made them, each one drawn as in its own chapter: token strip, three curves, head, wave. The chain is one row, from left to right: token strip, three curves, head, wave. The strip, the curve column and the wave are each 3.2 units wide, with 218 frames across that width, so a frame has the same width in each (about 190 px at 480p for each object, against the 2.2 units of chapter 8, which already reads); the head box is 1 unit wide and 3.45 tall, tall enough to span the three curve rows and their baselines; the gaps are 0.55. The row is centred under the heading. First move: in the left column, the sentence of main-plain fades in, one line after another (not written on), as three stacked lines in font size 30, "She keeps the", "fresh bread on" and "the top shelf.". Nothing else is on screen. Texts on screen: 3.``25%`((s) => {
        s.play(m.LaggedStart(...lines.map((line) => m.FadeIn(line)), { lagRatio: 0.5, runTime: 2 }));
      }),
    say`It becomes tokens, one for each sound, mark or space, with a pad at each end.`,
      show`The three lines fade into the token strip of main-plain, in the same place of the left column: violet boxes of equal width with no symbols (schematic), and a faint box at each end for the pads. The name tokens appears above the strip. The three lines leave. Texts on screen: 1.``50%`((s) => {
        s.play(m.FadeOut(...lines), m.FadeIn(stripEqual, { lagRatio: 0.05, runTime: 2 }));
        s.play(m.FadeIn(tokensName));
      }),
    say`The model takes the token ids, a voice id and speed.`,
    say`A text encoder embeds the tokens with the voice.`,
    say`The duration predictor gives each token a length, in frames.`,
      show`The boxes stretch and shrink from equal width to their real lengths in main-plain, as the kit draws them from curves.json. The pad boxes stay at the ends. Texts on screen: 1.``100%`((s) => {
        s.play(m.Transform(stripEqual, stripReal, { runTime: 3 }));
      }),
    say`A frame is twelve and a half milliseconds.`,

    paragraph`Expand builds a frame sequence from those lengths. Frame transformer A and the prosody head predict pitch, voicing and energy for each frame from that sequence. hard_prosody clamps them. Frame transformer B and the head then make the wave.`({
      sources: [
        "01-how-speech-is-made/notes.md",
        "../src/aula_voice/model.py",
        "../src/aula_voice/config.py",
        "../src/aula_voice/samples.py",
      ],
    }),
    say`Expand repeats each token state for its frames, marks each frame's place, and adds the voice again.`,
    say`From that frame sequence, frame transformer A and the prosody head predict three curves.`,
      show`A grey arrow grows from the right end of the token strip, to the right, into the middle column. At its end, three thin baselines appear, stacked: the places of the three curves, at the same scale as the strip (the same width for 218 frames). No name yet. Texts on screen: 1.``25%`((s) => {
        s.play(m.GrowArrow(arrowIn), m.Create(bases));
      }),
    say`Pitch is the log of F0 against two hundred hertz.`,
      show`The amber pitch curve of main-plain draws in, left to right, on the top baseline, on the octave axis, with its gaps. The name pitch appears over its left end. Texts on screen: 2.``50%`((s) => {
        s.play(m.Create(pitch, { runTime: 2 }), m.FadeIn(pitchName));
      }),
    say`Voicing says which frames are voiced.`,
      show`The teal voicing bar of main-plain grows on the middle baseline, in the same frames as the pitch curve. The name voicing appears over its left end. Texts on screen: 3.``50%`((s) => {
        s.play(m.Create(voicing, { runTime: 2 }), m.FadeIn(voicingName));
      }),
    say`Energy is one number for each frame.`,
      show`The blue energy curve of main-plain draws in, left to right, on the bottom baseline. The name energy appears over its left end. Texts on screen: 4.``50%`((s) => {
        s.play(m.Create(energy, { runTime: 2 }), m.FadeIn(energyName));
      }),
    say`hard_prosody clamps those three. Then frame transformer B and the head`,
      show`A grey box grows from the right edge of the curve column, to the right of the curves, with the name head in it. From the right end of each curve a thin line of its own colour (amber, teal, blue) runs to the left side of the box and ends in an arrowhead. A thin dashed grey line leaves the bottom of the token strip, goes down below the lowest baseline, runs right under the curve column, then goes up into the bottom of the head box and ends in an arrowhead, as chapter 1 feeds the tokens to the head (the sounds of each frame). It is schematic, as in chapter 1: the head really gets the state of frame transformer B. The three coloured lines end on the left side of the box, one at the height of each curve. The grey arrow and the baselines stay. Texts on screen: 5.``100%`((s) => {
        s.play(m.GrowFromEdge(headBox, m.LEFT), m.FadeIn(headLabel));
        s.play(m.Create(feeds), m.Create(dashed), { runTime: 1.5 });
      }),
    say`make the wave.`,
      show`A short grey arrow grows from the right side of the head box to the left end of the wave (the gap is 0.55). The green wave of main-plain grows from the tip of the arrow, left to right, as a mirrored outline, at the same width as the token strip. The name wave appears above it. Texts on screen: 6.``100%`((s) => {
        s.play(m.GrowArrow(arrowOut));
        s.play(m.GrowFromEdge(wave, m.LEFT), m.FadeIn(waveName), { runTime: 1.5 });
      }),

    paragraph`This model, run 6 at fifty thousand steps (release v0.2.0), is the student of a teacher, Kokoro, whose audio and token lengths it copies. It is small. On the same machine, with the same checkpoint and PyTorch, the same tokens give the same wave.`({
      sources: [
        "01-how-speech-is-made/notes.md",
        "../README.md",
        "../docs/model.md",
        "../src/aula_voice/model.py",
        "../src/aula_voice/data/kokoro.py",
        "../src/aula_voice/samples.py",
        "../tests/test_samples.py",
      ],
    }),
    say`This model is the student, run six, at fifty thousand steps.`,
      show`As in chapter 8, the model becomes one box, in this order. First the three curves slide to the right into the head box, which is at the right of the curve column (centre x about 1.9), and fade out as they enter it. Then the head box moves left to the centre, between the strip and the wave (x = 0), and grows into the model box: a grey outline of 3 px and a faint grey fill, the look of chapter 8's model box (and of chapter 1's head box that it grows from), 1.4 wide and 3.8 tall, with its top above the row and its body under it (room for a second row). Its name head changes to model, at size 26. The names pitch, voicing and energy, the three lines into the head, the dashed line and the baselines leave with the curves. The model box takes in everything before the head. At the same time, the grey arrow of the strip grows longer until it enters the left side of the box, at the height of the strip, and the short arrow of the wave grows longer from the right side of the box to the left end of the wave. The names head and model cross-fade while they travel with the box. Texts on screen: 3.``100%`((s) => {
        s.play(m.FadeOut(pitch, voicing, energy, pitchName, voicingName, energyName, bases, feeds, dashed, { shift: [0.9, 0] }), { runTime: 1.6 });
        const travel: m.Point = [MODEL.x - HEAD.x, MODEL.y - headMid];
        s.play(
          m.Transform(headBox, modelBox),
          m.Transform(arrowIn, arrowInLong),
          m.Transform(arrowOut, arrowOutLong),
          m.FadeOut(headLabel, { shift: travel }),
          m.FadeIn(modelLabel, { shift: travel }),
          { runTime: 2 },
        );
      }),
    say`It learns from a teacher, Kokoro.`,
      show`A grey box named Kokoro fades in above the model box. An arrow grows from the bottom of the Kokoro box down into the top of the model box, the direction means teacher to student, in training, and not an input at run time: chapter 7's arrow points up into its student box because there the student box is above, and this one points down because the model box is below. It has the look of chapter 7's Kokoro box (grey outline and faint fill), with the name only: chapter 7 also writes bf_emma and Apache-2.0 under its box. Texts on screen: 4.``40%`((s) => {
        s.play(m.FadeIn(kokoroBox, kokoroTitle));
        s.play(m.GrowArrow(kokoroArrow));
      }),
    say`It copies the audio of Kokoro, and the length of each token.`,
    say`It is small, about nine million parameters.`,
    show`The Kokoro box, its name and its arrow fade out, and nothing else changes: the model stands alone, with the token strip at its left and the wave at its right. Texts on screen: 3.``40%`((s) => {
        s.play(m.FadeOut(kokoroBox, kokoroTitle, kokoroArrow));
      }),
    say`It adds no random part, so on the same machine,`,
      show`As in chapter 8: a copy of the token strip lifts from the strip and settles in a second row under it, inside the height of the model box. An arrow grows from the copy into the left side of the model box. Texts on screen: 3. Kokoro is gone.``100%`((s) => {
        s.play(m.TransformFromCopy(stripEqual, strip2), { runTime: 1.5 });
        s.play(m.GrowArrow(arrowIn2));
      }),
    say`the same tokens give the same wave.`,
      show`An arrow grows from the right side of the model box, at the height of the copy, and a second wave grows from its end, left to right, under the first wave, on the same scale. Its input is the copy of the strip (the same tokens). It is the same main-plain data drawn twice, to show the idea, as in chapter 8. Texts on screen: 3. Kokoro is gone.``100%`((s) => {
        s.play(m.GrowArrow(arrowOut2));
        s.play(m.GrowFromEdge(wave2, m.LEFT), { runTime: 1.5 });
      }),

    paragraph`The recap ends on the whole chain, from the tokens to the wave.`({
      sources: ["recap"],
    }),
    say`That is the chain, from the tokens to the wave.`,
      show`The copy of the strip, its arrow, the second arrow and the second wave fade out. The whole chain stays, from left to right: the token strip, an arrow, the model box, an arrow, the wave. The model box shrinks to 1.4 wide and 1.6 tall around the row, and its name moves to its centre. The text of the sentence is not on screen in this picture: the strip stands for it. Texts on screen: 3.``25%`((s) => {
        s.play(m.FadeOut(strip2, arrowIn2, arrowOut2, wave2));
        s.play(m.Transform(headBox, shortBox), modelLabel.animate.moveTo([MODEL.x, Y0]));
      }),
    say`The next video opens the head.`,
    say`The one after that covers the teacher, the training and the weight files.`,
    ];
  },
});
