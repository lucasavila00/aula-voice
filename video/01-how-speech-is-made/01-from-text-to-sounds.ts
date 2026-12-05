import { defineChapter, embed, m, say, show } from "@beff/aula";

import {
  baseline,
  DIM,
  ENERGY,
  energyCurve,
  frames,
  frameX,
  INK,
  paragraph,
  PITCH,
  pitchCurve,
  sample,
  tokenStrip,
  TOKEN,
  VOICE,
  voicingBar,
  waveShape,
  type Box,
  type Token,
} from "./kit.ts";

const SENTENCE = ["She keeps the", "fresh bread on", "the top shelf."];
const LABEL_X = 5.4;
const ROW_LEFT = -4.8;
const LANES = [-6.65, -6.35, -6.05, -5.75];

const label = (text: string, y: number): m.Mobject =>
  m.Text(text, { fontSize: 26, color: INK }).nextTo([LABEL_X, y], m.RIGHT, { buff: 0 });

/** A thin arrow that leaves the left end of a row, runs left to its lane and down into the head box. */
function feed(y: number, lane: number, boxTop: number, color: m.Color, dashed: boolean): m.Mobject {
  const x0 = ROW_LEFT - 0.1;
  const tip = m.Polygon([lane - 0.08, boxTop + 0.17], [lane + 0.08, boxTop + 0.17], [lane, boxTop]).setStroke(color, { width: 0 }).setFill(color, { opacity: 1 });
  const stem: m.Point[][] = [[[x0, y], [lane, y]], [[lane, y], [lane, boxTop + 0.17]]];
  const lines = stem.map(([a, b]) =>
    dashed ? m.DashedLine(a!, b!, { numDashes: 14 }).setStroke(color, { width: 3, opacity: 1 }) : m.Line(a!, b!).setStroke(color, { width: 3, opacity: 1 }),
  );
  return m.VGroup(...lines, tip);
}

export default defineChapter({
  heading: "From text to sounds",
  metaphor: "a stack of rows on one time axis, built one row at a time.",
  rows: () => {
    const plain = sample("main-plain");
    const total = frames(plain);
    const left = ROW_LEFT;
    const right = 5.2;
    const row = (bottom: number, top: number): Box => ({ left, right, bottom, top });
    const tokBox = row(1.9, 2.45);
    const pitchBox = row(0.55, 1.55);
    const voiceBox = row(-0.15, 0.2);
    const energyBox = row(-1.35, -0.45);
    const waveBox = row(-2.9, -1.7);
    const axisY = -3.35;
    const mid = (b: Box) => (b.top + b.bottom) / 2;

    const inner = plain.tokens.slice(1, -1);
    const pads = [plain.tokens[0]!, plain.tokens[plain.tokens.length - 1]!];
    const first = inner[0]!.start;
    const span = inner[inner.length - 1]!.start + inner[inner.length - 1]!.frames - first;
    const equal: Token[] = inner.map((t, i) => ({ symbol: t.symbol, start: first + (i * span) / inner.length, frames: span / inner.length }));

    const bases = m.VGroup(...[tokBox, pitchBox, voiceBox, energyBox, waveBox].map((b) => baseline(b)));
    const stripReal = tokenStrip(plain.tokens, tokBox, total, { symbols: false });
    const equalBoxes = tokenStrip(equal, tokBox, total, { symbols: false }).submobjects[0]!;
    equalBoxes.submobjects.forEach((r) => r.setStroke(TOKEN, { width: 1.5, opacity: 0.6 }).setFill(TOKEN, { opacity: 0 }));
    const stripEqual = equalBoxes;
    const stripInner = tokenStrip(inner, tokBox, total, { symbols: false }).submobjects[0]!;
    const [padStart, padEnd] = tokenStrip(pads, tokBox, total, { symbols: false }).submobjects[0]!.submobjects as [m.Mobject, m.Mobject];
    const pitch = pitchCurve(plain.hz, pitchBox, total);
    const voicing = voicingBar(plain.voiced, voiceBox, total);
    const energy = energyCurve(plain.energy, energyBox, total);
    const wave = waveShape(plain.peak, waveBox, total);

    const english = SENTENCE.map((t) => m.Text(t, { fontSize: 34, color: INK }));
    m.VGroup(...english).arrange(m.RIGHT, { buff: 0.4 }).moveTo([(left + right) / 2, mid(tokBox) + 0.1]);
    // Align the pieces by the baseline: the bottom of one letter that sits on it ("h", "r", "t").
    const baselines = english.map((piece, i) => {
      const at = [...SENTENCE[i]!.replace(/\s/g, "")].findIndex((c) => "hrt".includes(c));
      return piece.submobjects[at]!.getBottom()[1]!;
    });
    english.forEach((piece, i) => piece.shift([0, baselines[0]! - baselines[i]!]));

    const axis = m.Arrow([left - 0.1, axisY], [right + 0.2, axisY], { color: DIM, strokeWidth: 3 });
    const timeLabel = label("time", axisY);
    const x0 = frameX(tokBox, total, 0);
    const x1 = frameX(tokBox, total, 80);
    const ticks = m.VGroup(...[x0, x1].map((x) => m.Line([x, axisY - 0.14], [x, axisY + 0.14]).setStroke(DIM, { width: 3, opacity: 1 })));
    const secondLabel = m.Text("1 s", { fontSize: 26, color: INK }).moveTo([(x0 + x1) / 2, axisY - 0.4]);

    const tokensLabel = label("tokens", mid(tokBox));
    const pitchLabel = label("pitch", mid(pitchBox));
    const voicingLabel = label("voicing", mid(voiceBox));
    const energyLabel = label("energy", mid(energyBox));
    const waveLabel = label("wave", mid(waveBox));

    const headY = mid(waveBox);
    const headX = -6.2;
    const headBox = m.Rectangle({ width: 1.2, height: 0.8 }).setStroke(DIM, { width: 3, opacity: 1 }).setFill(DIM, { opacity: 0.25 }).moveTo([headX, headY]);
    const headLabel = m.Text("head", { fontSize: 26, color: INK }).moveTo([headX, headY]);
    const boxTop = headY + 0.4;
    const feeds = [
      feed(mid(tokBox), LANES[0]!, boxTop, DIM, true),
      feed(mid(pitchBox), LANES[1]!, boxTop, PITCH, false),
      feed(mid(voiceBox), LANES[2]!, boxTop, VOICE, false),
      feed(mid(energyBox), LANES[3]!, boxTop, ENERGY, false),
    ];
    const out = m.Arrow([headX + 0.6, headY], [left - 0.05, headY], { color: DIM, strokeWidth: 4, buff: 0.1 });

        return [
    paragraph`The video asks how a small model makes speech. This model is a narrator for aula videos. The video follows one sentence, as five rows on one time axis, from the tokens to the wave.`({
      sources: ["01-how-speech-is-made/notes.md", "../README.md", "../src/aula_voice/model.py"],
    }),
    say`How does a small model make speech?`,
    show`The stack of "main-plain" draws in from the left, five rows on one time axis, from top to bottom: the token strip, the pitch curve, the voicing bar, the energy curve and the wave, with no labels yet.``100%`((s) => {
      s.add(bases);
      s.play(m.Create(stripReal), m.Create(pitch), m.Create(voicing), m.Create(energy), m.Create(wave), { runTime: 2 });
    }),
    say`This small model is a narrator for aula videos. Here is one sentence that it makes, in five rows.`,
    say`All five rows share one time axis.`,
    show`An arrow along the bottom of the stack, pointing right, is the time axis. It has the label "time" at its end.``25%`((s) => {
      s.play(m.Create(axis), m.FadeIn(timeLabel));
    }),

    paragraph`The text becomes tokens before the model starts. The front end is Kokoro's: misaki's British G2P with eSpeak NG en-gb for unknown words, then Kokoro's token table, with a pad at each end.`({
      sources: [
        "01-how-speech-is-made/notes.md",
        "../README.md",
        "../docs/model.md",
        "../src/aula_voice/text.py",
        "../src/aula_voice/model.py",
      ],
    }),
    say`Let us build it again, in order. First, the text.`,
    show`The five rows fade out, and the time axis stays. The sentence of the sample appears, one piece after another, in three pieces of three words above the empty stack.``25%`((s) => {
      s.play(m.FadeOut(stripReal, pitch, voicing, energy, wave), m.FadeIn(...english, { lagRatio: 0.4, runTime: 2 }));
    }),
    say`The text becomes tokens before the model starts. The front end is Kokoro's.`,
    say`It is misaki's British G2P, with eSpeak NG for British English on unknown words, then Kokoro's token table.`,
    show`The three pieces of the sentence fade into a strip of hollow violet boxes with a thin outline: one box for each token, all of the same width (schematic), with no symbols inside. The label "tokens" appears at the right of the strip.``50%`((s) => {
      s.play(m.FadeOut(...english), m.FadeIn(stripEqual, { lagRatio: 0.05, runTime: 2 }));
      s.play(m.FadeIn(tokensLabel));
    }),
    say`There is one token for each sound, mark or space. A pad token marks each end.`,
    show`Two faint boxes slide in at the start and at the end of the strip, from outside it. They are the pads.``25%`((s) => {
      s.play(m.FadeIn(padStart, { shift: [0.5, 0] }), m.FadeIn(padEnd, { shift: [-0.5, 0] }));
    }),

    paragraph`The model takes three inputs: the token ids, a voice id (bf_emma in these samples), and speed. A text encoder embeds the tokens with the voice. The duration predictor then gives each token a whole number of frames. The audio is twenty-four kilohertz. A frame is three hundred samples, twelve and a half milliseconds, eighty in each second. One Kokoro duration frame of six hundred samples is exactly two student frames. Speed of one point oh keeps the predicted durations.`({
      sources: [
        "01-how-speech-is-made/notes.md",
        "../docs/arch/run-6-arm-23.md",
        "../docs/model.md",
        "../src/aula_voice/model.py",
        "../src/aula_voice/config.py",
      ],
    }),
    say`Now the model starts. Its inputs are the token ids, a voice id, and speed.`,
    say`These samples use the voice bf_emma.`,
    say`A text encoder embeds the tokens with that voice.`,
    say`Then the duration predictor gives each token a length. Each length is a whole number of frames.`,
    show`The boxes stretch and shrink from the same width to their real lengths, and they fill and their outline turns solid. The strip now fills the time axis, and the pad boxes keep their place at each end.``50%`((s) => {
      s.play(m.Transform(stripEqual, stripInner, { runTime: 3 }));
    }),
    say`The audio is twenty-four kilohertz, Kokoro's rate.`,
    say`A frame is three hundred samples: twelve and a half milliseconds. There are eighty frames in each second.`,
    show`Two ticks on the time axis mark the first second, with the label "1 s". The label "time" fades out.``25%`((s) => {
      s.play(m.FadeOut(timeLabel), m.Create(ticks), m.FadeIn(secondLabel));
    }),
    say`One Kokoro duration frame of six hundred samples is exactly two student frames.`,
    say`Speed is one point oh when the durations stay as predicted.`,

    paragraph`Expand repeats each token's encoder state for its frames, marks each frame's place inside its token, and adds the voice again, so the next net reads a frame sequence. Frame transformer A (the prosody stack) and the prosody head predict pitch, voicing and energy for each frame from that sequence. hard_prosody clamps those three values. Frame transformer B (the acoustic stack) and the head then make the wave. Later chapters keep that path and override one of the three curves before the head, one probe at a time.`({
      sources: [
        "01-how-speech-is-made/notes.md",
        "../src/aula_voice/model.py",
        "../src/aula_voice/samples.py",
        "../src/aula_voice/config.py",
      ],
    }),
    say`Next, expand. It repeats each token's encoder state for that many frames.`,
    say`It also marks each frame's place inside its token, and adds the voice again.`,
    say`That frame sequence is what the next net reads.`,
    say`Frame transformer A, the prosody stack, and the prosody head, then predict three values for each frame from that sequence.`,
    say`The first is pitch: the log of F0 against two hundred hertz. We draw it only where the frame is voiced.`,
    show`The amber pitch curve draws in from the left under the strip, with the label "pitch". It has gaps where the frame is not voiced.``50%`((s) => {
      s.play(m.Create(pitch, { runTime: 2 }), m.FadeIn(pitchLabel));
    }),
    say`The second is voicing: a score that says which frames are voiced.`,
    show`The teal voicing bar draws in under the pitch curve, with the label "voicing".``75%`((s) => {
      s.play(m.Create(voicing), m.FadeIn(voicingLabel));
    }),
    say`The third is energy: how loud the frame is.`,
    show`The blue energy curve draws in under the voicing bar, with the label "energy".``75%`((s) => {
      s.play(m.Create(energy), m.FadeIn(energyLabel));
    }),
    say`hard_prosody clamps those three values.`,
    say`Then frame transformer B, the acoustic stack, and the head make the wave.`,
    show`A grey box with the label "head" appears at the left of the bottom row. Three thin arrows, amber, teal and blue, run from the three curves into it, and a fourth thin dashed grey arrow runs from the token strip into it (schematic: the head really gets the state of frame transformer B). Then the green wave draws out of it, with the label "wave". The full stack is on screen again.``100%`((s) => {
      s.play(m.FadeIn(headBox, headLabel));
      s.play(...feeds.map((f) => m.Create(f)));
      s.play(m.Create(out), m.Create(wave), m.FadeIn(waveLabel));
    }),
    say`Here is the plain sample of this sentence, with no edit.`,
    embed`The file samples/main-plain.wav, the plain sample of the sentence "She keeps the fresh bread on the top shelf." It has no edit. It is 2.7 seconds long, and the stack of its five rows stays on screen.`("samples/main-plain.wav"),
    say`The next chapters take this chain one step at a time.`,
    say`In each of the next four chapters, we keep the plan and override one input to the head, and we see what moves.`,
    ];
  },
});
