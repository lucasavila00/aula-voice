import { defineChapter, embed, m, say, show } from "@beff/aula";

import {
  DIM,
  ENERGY,
  FAINT,
  INK,
  PITCH,
  TOKEN,
  VOICE,
  baseline,
  energyCurve,
  frameX,
  paragraph,
  pitchCurve,
  sample,
  tokenStrip,
  voicingBar,
  waveShape,
  type Box,
} from "./kit.ts";

const TOTAL = 218;
const LEFT = -5.4;
const RIGHT = 6.8;
const ruler: Box = { left: LEFT, right: RIGHT, bottom: 0, top: 0 };
const x = (frame: number) => frameX(ruler, TOTAL, frame);

const EARLY = -1.8;
const ROW1 = 2.0;
const ROW2 = 0.9;
const ROW2_WITH_WAVES = -0.85;
const ROW_HEIGHT = 0.7;
const FINAL_SHIFT = -1.4;
const FINAL_ROW2 = -1.0;
const rowBox = (bottom: number): Box => ({ left: LEFT, right: RIGHT, bottom, top: bottom + ROW_HEIGHT });

const RULER_Y = 2.88;
const PITCH_BOX: Box = { left: LEFT, right: RIGHT, bottom: -0.5, top: 0.7 };
const VOICING_BOX: Box = { left: LEFT, right: RIGHT, bottom: -1.3, top: -0.9 };
const ENERGY_BOX: Box = { left: LEFT, right: RIGHT, bottom: -3.1, top: -1.7 };
const WAVE_BOX_1: Box = { left: LEFT, right: RIGHT, bottom: 0.0, top: 1.35 };
const WAVE_BOX_2: Box = { left: LEFT, right: RIGHT, bottom: -2.6, top: -1.05 };

const text = (value: string, at: m.Point, color: m.Color = DIM, fontSize = 22) =>
  m.Text(value, { fontSize, color }).moveTo(at);
const line = (a: m.Point, b: m.Point, color: m.Color, width = 2, opacity = 1) =>
  m.Line(a, b).setStroke(color, { width, opacity });
const bracket = (frame0: number, frame1: number, y: number, color: m.Color = DIM) =>
  m.Polyline([x(frame0), y + 0.1], [x(frame0), y], [x(frame1), y], [x(frame1), y + 0.1]).setStroke(color, { width: 2, opacity: 1 });
const boxesOf = (strip: m.Mobject) => strip.submobjects[0]!.submobjects;

export default defineChapter({
  heading: "Durations",
  metaphor: "a row of planks on a ruler: each plank is as long as its token.",
  rows: () => {
    const plain = sample("main-plain");
    const equal = sample("main-durations-equal");

    const drop = <T extends m.Mobject>(mobject: T): T => mobject.shift([0, EARLY]);
    const strip1 = drop(tokenStrip(plain.tokens, rowBox(ROW1), TOTAL, { symbols: true }));
    const label1 = drop(text("plain", [-6.25, ROW1 + 0.25]));
    const rulerLine = drop(line([x(0), RULER_Y], [x(TOTAL), RULER_Y], DIM));
    const tick = (frame: number) => line([x(frame), RULER_Y - 0.09], [x(frame), RULER_Y + 0.09], DIM);
    const firstTick = drop(tick(0));
    const secondTicks = drop(m.VGroup(tick(80), tick(160)));
    const secondLabels = drop(m.VGroup(text("1 s", [x(80), RULER_Y + 0.33]), text("2 s", [x(160), RULER_Y + 0.33])));

    const VOWEL_LABEL = "ɛ";
    const SMALL_A = 13;
    const SMALL_B = 19;
    const CELL = 0.7;
    const LIFT_Y = -1.1;
    const lifted = [
      { index: SMALL_A, frames: plain.tokens[SMALL_A]!.frames, word: "ð", center: -3.3 },
      { index: SMALL_B, frames: plain.tokens[SMALL_B]!.frames, word: VOWEL_LABEL, center: 0.3 },
    ].map((item) => {
      const width = item.frames * CELL;
      const big = m
        .Rectangle({ width, height: 1 })
        .setStroke(TOKEN, { width: 2, opacity: 1 })
        .setFill(TOKEN, { opacity: 0.25 })
        .moveTo([item.center, LIFT_Y]);
      const dividers = m.VGroup(
        ...Array.from({ length: item.frames - 1 }, (_, k) => {
          const dividerX = item.center - width / 2 + (k + 1) * CELL;
          return line([dividerX, LIFT_Y - 0.5], [dividerX, LIFT_Y + 0.5], TOKEN);
        }),
      );
      const token = plain.tokens[item.index]!;
      const stripBottom = ROW1 + EARLY;
      const guides = m.VGroup(
        line([x(token.start), stripBottom], [item.center - width / 2, LIFT_Y + 0.5], TOKEN, 1.5, 0.6),
        line([x(token.start + token.frames), stripBottom], [item.center + width / 2, LIFT_Y + 0.5], TOKEN, 1.5, 0.6),
      );
      const symbol = text(item.word, [item.center, LIFT_Y - 1.25], INK, 30);
      const count = text(`${item.frames} frames`, [item.center, LIFT_Y - 0.8]);
      return { ...item, big, dividers, guides, symbol, count, small: boxesOf(strip1)[item.index]! };
    });

    // Second row starts on ROW2. Fade plain→equal rather than Transform: morphing IPA into
    // narrow slots trips "tiny text".
    const strip2 = drop(tokenStrip(plain.tokens, rowBox(ROW2), TOTAL, { symbols: true }));
    const strip2Equal = drop(tokenStrip(equal.tokens, rowBox(ROW2), TOTAL, { symbols: true }));
    const label2 = drop(text("plain", [-6.25, ROW2 + 0.25]));
    const label2Equal = drop(text("equal", [-6.25, ROW2 + 0.25]));
    const total = drop(m.VGroup(bracket(0, TOTAL, 0.6), text("218 frames", [x(TOTAL / 2), 0.3])));

    const pitchLabel = text("pitch", [-6.25, (PITCH_BOX.top + PITCH_BOX.bottom) / 2]);
    const voicingLabel = text("voicing", [-6.25, (VOICING_BOX.top + VOICING_BOX.bottom) / 2]);
    const energyLabel = text("energy", [-6.25, (ENERGY_BOX.top + ENERGY_BOX.bottom) / 2]);
    const plotLabels = m.VGroup(pitchLabel, voicingLabel, energyLabel);
    const axes = m.VGroup(
      baseline(PITCH_BOX),
      baseline(VOICING_BOX),
      baseline(ENERGY_BOX),
      ...[80, 160].map((frame) =>
        m.DashedLine([x(frame), PITCH_BOX.top + 0.05], [x(frame), ENERGY_BOX.bottom - 0.08]).setStroke(FAINT, { width: 2, opacity: 1 }),
      ),
    );
    const plainCurves = m.VGroup(
      pitchCurve(plain.hz, PITCH_BOX, TOTAL, DIM),
      voicingBar(plain.voiced, VOICING_BOX, TOTAL, DIM).setFill(DIM, { opacity: 0.5 }),
      energyCurve(plain.energy, ENERGY_BOX, TOTAL, DIM),
    );
    const equalPitch = pitchCurve(equal.hz, PITCH_BOX, TOTAL, PITCH);
    const equalVoicing = voicingBar(equal.voiced, VOICING_BOX, TOTAL, VOICE).setFill(VOICE, { opacity: 1 });
    const equalEnergy = energyCurve(equal.energy, ENERGY_BOX, TOTAL, ENERGY);
    const lastVoiced = (voiced: number[]) => voiced.length - voiced.slice().reverse().findIndex((v) => v > 0.5);
    const plainEnd = line([x(lastVoiced(plain.voiced)), 2.78], [x(lastVoiced(plain.voiced)), ENERGY_BOX.bottom - 0.1], DIM, 2, 1);
    const equalEnd = line([x(lastVoiced(equal.voiced)), 2.78], [x(lastVoiced(equal.voiced)), ENERGY_BOX.bottom - 0.1], VOICE, 2, 1);

    const wave1 = waveShape(plain.peak, WAVE_BOX_1, TOTAL);
    const wave2 = waveShape(equal.peak, WAVE_BOX_2, TOTAL);
    const longTokens = plain.tokens.slice(-3, -1);
    const longBrackets = m.VGroup(...longTokens.map((token) => bracket(token.start, token.start + token.frames, 1.85)));
    // Place the two frame counts on separate rows so the narrow adjacent boxes do not overlap.
    const longNumbers = m.VGroup(
      text(`${longTokens[0]!.frames} frames`, [x(longTokens[0]!.start + longTokens[0]!.frames / 2), 1.56], DIM, 20),
      text(`${longTokens[1]!.frames} frames`, [x(longTokens[1]!.start + longTokens[1]!.frames / 2), 1.2], DIM, 20),
    );

    const JOIN = SMALL_B;
    const joinA = plain.tokens[JOIN]!;
    const joinB = equal.tokens[JOIN]!;
    const joinLines = m.VGroup(
      line([x(joinA.start), ROW1 + FINAL_SHIFT], [x(joinB.start), FINAL_ROW2 + ROW_HEIGHT], INK, 2, 0.9),
      line([x(joinA.start + joinA.frames), ROW1 + FINAL_SHIFT], [x(joinB.start + joinB.frames), FINAL_ROW2 + ROW_HEIGHT], INK, 2, 0.9),
    );
    // Sit clear of the strip phonemes; the join is about where the same vowel lands, not another glyph pile-up.
    const joinWord = text(
      VOWEL_LABEL,
      [(x(joinA.start + joinA.frames) + x(joinB.start + joinB.frames)) / 2 + 1.35, (ROW1 + FINAL_SHIFT + FINAL_ROW2 + ROW_HEIGHT) / 2],
      INK,
      30,
    );

    return [
      paragraph`The duration predictor gives each token a length in frames. Expand builds a frame timeline from those lengths; from that timeline the model predicts pitch, voicing and energy.`({
        sources: [
          "01-how-speech-is-made/notes.md",
          "../src/aula_voice/model.py",
          "../docs/model.md",
        ],
      }),
      say`The duration predictor gives each token a length. A pad marks each end.`,
      show`the token strip of the plain sample grows from left to right along a ruler, one violet box for each token, each box as wide as its length and labelled with its IPA symbol, with a faint pad box at each end``40%`((s) => {
        s.play(
          m.Create(rulerLine),
          m.FadeIn(firstTick),
          m.FadeIn(label1),
          m.FadeIn(strip1, { lagRatio: 0.04, runTime: 2 }),
        );
      }),
      say`Here is the plain sample.`,
      embed`the file main-plain.wav, the plain sample, 2.7 seconds long, over the token strip of the plain sample`("samples/main-plain.wav"),
      say`A length is a whole number of frames.`,
      show`two ticks of the ruler, at one second and two seconds``25%`((s) => {
        s.play(m.FadeIn(secondTicks), m.FadeIn(secondLabels));
      }),
      say`Expand builds a frame timeline from those lengths.`,
      show`two boxes of the strip lift out and grow larger, with thin lines from their place in the strip, labelled with their symbols``30%`((s) => {
        s.play(
          ...lifted.map((item) => m.TransformFromCopy(item.small, item.big)),
          ...lifted.map((item) => m.FadeIn(item.guides)),
          m.FadeIn(...lifted.map((item) => item.symbol)),
        );
      }),
      say`That timeline is what the next net reads to predict pitch, voicing and energy.`,

      paragraph`Change only the lengths: every token between the pads gets the same length. Expand rebuilds the timeline, so the three curves are predicted again.`({
        sources: [
          "01-how-speech-is-made/notes.md",
          "01-how-speech-is-made/curves.json",
          "../src/aula_voice/samples.py",
        ],
      }),
      say`Now change only the lengths.`,
      show`the two lifted boxes go back into the strip, and a copy of the strip appears on a second row on the same ruler, with its label plain``25%`((s) => {
        s.play(
          ...lifted.map((item) => m.Transform(item.big, item.small.copy())),
          ...lifted.flatMap((item) => [m.FadeOut(item.guides), m.FadeOut(item.symbol)]),
        );
        s.remove(...lifted.map((item) => item.big));
        s.play(m.FadeIn(strip2, label2));
      }),
      say`Every token between the pads gets the same length.`,
      show`the boxes of the second row change width until all the boxes between the pads are equal, while the boxes of the first row stay as they are, and the label of the second row changes to equal``20%`((s) => {
        // Fade, do not Transform: morphing IPA glyphs into the equal-width boxes creates mid-tween tiny text.
        s.play(m.FadeOut(strip2), m.Transform(label2, label2Equal));
        s.remove(strip2);
        s.play(m.FadeIn(strip2Equal));
      }),
      say`Here is the sample with equal lengths.`,
      embed`the file main-durations-equal.wav, the sample with equal lengths, 2.7 seconds long, over the two rows, plain above and equal below`("samples/main-durations-equal.wav"),

      paragraph`Equal lengths rebuild the timeline, so pitch, voicing and energy are predicted again. The head then remakes the wave from those curves.`({
        sources: [
          "01-how-speech-is-made/notes.md",
          "01-how-speech-is-made/curves.json",
          "../src/aula_voice/model.py",
          "../src/aula_voice/samples.py",
        ],
      }),
      say`Equal lengths rebuild the timeline. The curves are predicted again on that new timeline.`,
      show`the ruler and the two rows move up, and three empty plots appear below them on the same ruler, one for pitch, one for voicing and one for energy``40%`((s) => {
        const up: m.Point = [0, -EARLY];
        s.play(
          ...[rulerLine, firstTick, secondTicks, secondLabels, label1, strip1, label2, strip2Equal].map((item) => item.animate.shift(up)),
        );
        s.play(m.FadeIn(axes), m.FadeIn(plotLabels));
      }),
      say`Here are the three curves of the plain sample, then of the equal sample.`,
      show`the grey curves of the plain sample draw, then the equal sample draws on top in amber, teal and blue``60%`((s) => {
        s.play(m.Create(plainCurves.submobjects[0]!));
        s.play(m.FadeIn(plainCurves.submobjects[1]!, { lagRatio: 0.15 }));
        s.play(m.Create(plainCurves.submobjects[2]!));
        s.play(m.Create(equalPitch), m.FadeIn(equalVoicing, { lagRatio: 0.15 }), m.Create(equalEnergy));
      }),
      say`From the curves, the head makes the wave.`,
      show`the plots and the curves fade out, the second row moves down, and under each row the green wave of its sample grows from left to right on the same ruler``50%`((s) => {
        s.play(
          m.FadeOut(axes, plotLabels, plainCurves, equalPitch, equalVoicing, equalEnergy),
          strip2Equal.animate.shift([0, ROW2_WITH_WAVES - ROW2]),
          label2.animate.shift([0, ROW2_WITH_WAVES - ROW2]),
        );
        s.play(m.DrawBorderThenFill(wave1), m.DrawBorderThenFill(wave2));
      }),
      say`In the plain sample the wave goes flat inside the last two long tokens. With equal lengths, the wave runs almost to the end.`,
      show`a bracket under the last two boxes of the first row, between the row and its wave``25%`((s) => {
        s.play(m.FadeIn(longBrackets));
      }),

      paragraph`The model predicts each length. Change the lengths, and the same token lands at another place in time.`({
        sources: [
          "01-how-speech-is-made/notes.md",
          "../src/aula_voice/model.py",
          "01-how-speech-is-made/curves.json",
        ],
      }),
      say`The model predicts each length. Change the lengths, and the same token lands at another place in time.`,
      show`the bracket and the waves fade out, the ruler and the first row move down to the middle, the second row sits below them, and two thin lines join the box of the vowel in fresh in the first row to its box in the second row, and the symbol ɛ beside the lines``40%`((s) => {
        // Fade strip IPA first so the join ɛ is not sitting on neighbouring phonemes.
        const strip1Labels = strip1.submobjects[1]!;
        s.play(m.FadeOut(longBrackets, wave1, wave2, strip1Labels));
        s.remove(strip1Labels);
        s.play(
          ...[rulerLine, firstTick, secondTicks, secondLabels, label1, strip1].map((item) => item.animate.shift([0, FINAL_SHIFT])),
          strip2Equal.animate.shift([0, FINAL_ROW2 - ROW2_WITH_WAVES]),
          label2.animate.shift([0, FINAL_ROW2 - ROW2_WITH_WAVES]),
        );
        s.play(m.Create(joinLines), m.FadeIn(joinWord));
      }),
    ];
  },
});
