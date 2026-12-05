import { defineChapter, embed, m, say, show } from "@beff/aula";

import {
  DIM,
  FAINT,
  INK,
  PITCH,
  VOICE,
  baseline,
  frames,
  paragraph,
  pitchCurve,
  sample,
  tokenStrip,
  voicingBar,
  type Box,
} from "./kit.ts";

/** The symbols of the vowel tokens of the sentence (the length mark is not a vowel token). */
const VOWELS = new Set(["i", "ə", "ɛ", "ɒ"]);

/** A mel distance as the video says it: two decimals. */
function twoDecimals(value: number): number {
  return Math.round(value * 100) / 100;
}

function label(text: string, x: number, y: number, color: m.Color = DIM, fontSize = 28): m.Mobject {
  const t = m.Text(text, { fontSize, color });
  return t.moveTo([x + t.width / 2, y]);
}

export default defineChapter({
  heading: "Voicing",
  metaphor: "a switch under each frame: the pitch line is drawn only where the switch is on.",
  rows: () => {
    const plain = sample("main-plain");
    const all = sample("main-voicing-all");
    const total = frames(plain);

    const pitchBox: Box = { left: -6.4, right: 6.4, bottom: -0.1, top: 2.7 };
    const voiceBox: Box = { left: -6.4, right: 6.4, bottom: -1.5, top: -0.8 };
    const vowelBox: Box = { left: -6.4, right: 6.4, bottom: -2.9, top: -2.3 };

    const pitchBase = baseline(pitchBox);
    const voiceBase = baseline(voiceBox);
    const pitchName = label("pitch", pitchBox.left, pitchBox.top - 0.1);
    const voiceName = label("voicing", voiceBox.left, voiceBox.top + 0.25);
    const vowelName = label("vowel tokens", vowelBox.left, vowelBox.top + 0.25);

    const plainCurve = pitchCurve(plain.hz, pitchBox, total);
    const plainBar = voicingBar(plain.voiced, voiceBox, total);
    const vowels = tokenStrip(
      plain.tokens.filter((t) => t.symbol !== null && VOWELS.has(t.symbol)),
      vowelBox,
      total,
      { symbols: false },
    );

    const greyCurve = pitchCurve(plain.hz, pitchBox, total, DIM);
    const greyBar = voicingBar(plain.voiced, voiceBox, total, DIM);
    const allBar = voicingBar(all.voiced, voiceBox, total);
    const allCurve = pitchCurve(all.hz, pitchBox, total);

    const blink = (group: m.Mobject) =>
      m.LaggedStart(...group.submobjects.map((part) => m.Indicate(part, { scaleFactor: 1, color: INK })), { lagRatio: 0.3 });
    const blinkPairs = (curve: m.Mobject, bar: m.Mobject) =>
      m.LaggedStart(
        ...bar.submobjects.map((part, i) =>
          m.AnimationGroup(
            m.Indicate(part, { scaleFactor: 1, color: INK }),
            m.Indicate(curve.submobjects[i]!, { scaleFactor: 1, color: INK }),
          ),
        ),
        { lagRatio: 0.3 },
      );

    const rows = [
      { name: "all voiced", value: twoDecimals(all.mel_distance!), color: VOICE, y: 1.3 },
      { name: "none voiced", value: twoDecimals(sample("main-voicing-none").mel_distance!), color: VOICE, y: 0.1 },
      { name: "flat pitch", value: twoDecimals(sample("main-pitch-flat").mel_distance!), color: PITCH, y: -1.1 },
    ];
    const zeroX = -2.0;
    const perUnit = 15;
    const names = rows.map((r) => {
      const t = m.Text(r.name, { fontSize: 28, color: INK });
      return t.moveTo([zeroX - 0.35 - t.width / 2, r.y]);
    });
    const bars = rows.map((r) =>
      m
        .Rectangle({ width: r.value * perUnit, height: 0.7 })
        .setStroke(r.color, { width: 0 })
        .setFill(r.color, { opacity: 0.85 })
        .moveTo([zeroX + (r.value * perUnit) / 2, r.y]),
    );
    const values = rows.map((r, i) => {
      const t = m.Text(r.value.toFixed(2), { fontSize: 28, color: INK });
      return t.moveTo([zeroX + r.value * perUnit + 0.2 + t.width / 2, r.y]);
    });
    const zeroMark = m.Rectangle({ width: 0.06, height: 3.2 }).setStroke(DIM, { width: 0 }).setFill(DIM, { opacity: 1 }).moveTo([zeroX, 0.1]);
    const axis = m.Line([zeroX, -2.0], [zeroX + 0.4 * perUnit + 0.5, -2.0]).setStroke(DIM, { width: 2, opacity: 1 });
    const axisName = label("mel distance", zeroX + 0.4 * perUnit + 0.5 - 2.1, -2.45, INK, 28);
    const flatX = zeroX + rows[2]!.value * perUnit;
    const flatGuide = m
      .Line([flatX, rows[2]!.y + 0.35], [flatX, rows[0]!.y + 0.35])
      .setStroke(PITCH, { width: 4, opacity: 1 });

    return [
    paragraph`Voicing is a yes or no for each frame, and the pitch curve is drawn only on the voiced frames.`({
      sources: [
        "01-how-speech-is-made/notes.md",
        "01-how-speech-is-made/curves.json",
        "../src/aula_voice/model.py",
        "../src/aula_voice/samples.py",
      ],
    }),
    say`Here is the pitch curve of one sentence, as the model makes it: the plain sample.`,
    show`The amber pitch curve of the plain sample draws from left to right on its octave axis, in a box with a faint baseline row under it. It is in nine pieces, one of them a single frame, with gaps between them.``50%`((s) => {
      s.play(m.FadeIn(pitchBase, voiceBase, pitchName), m.Create(plainCurve));
    }),
    say`It has gaps. They come from voicing, a yes or no for each frame.`,
    show`In the row under the curve, a teal bar grows in each stretch of voiced frames, left to right. Each bar sits under one piece of the amber curve, and each gap of the curve sits over an empty stretch of the row.``25%`((s) => {
      s.play(
        m.FadeIn(voiceName),
        m.LaggedStart(...plainBar.submobjects.map((bar) => m.GrowFromEdge(bar, m.LEFT)), { lagRatio: 0.3 }),
      );
    }),
    say`The curve is drawn only on the yes frames, the voiced ones.`,
    show`Each amber piece of the curve and the teal bar under it light up together, from left to right, then return to their colours.``50%`((s) => {
      s.play(blinkPairs(plainCurve, plainBar));
    }),
    say`Here is the plain sample.`,
    embed`The plain sample, main-plain.wav, 2.7 seconds long, plays while the picture holds its pitch curve and its voicing bar.`("samples/main-plain.wav"),

    paragraph`The same prosody head that predicts pitch also makes a voiced score for each frame, its second output, and hard_prosody turns each score into one if it is above zero, and zero if not. This release has no vowel rule: Config.voiced_vowels is off.`({
      sources: ["../src/aula_voice/model.py", "../src/aula_voice/config.py", "../docs/model.md", "01-how-speech-is-made/notes.md", "../src/aula_voice/samples.py"],
    }),
    say`The same prosody head makes a voiced score for each frame, its second output.`,
    show`The amber pitch curve turns grey, as the reference, and the teal bar stays: the picture is about voicing.``25%`((s) => {
      s.play(m.ReplacementTransform(plainCurve, greyCurve));
    }),
    say`The vowel tokens of the sentence sit under the bar for context. They do not force voicing on this release.`,
    show`Under the teal bar, the violet boxes of the vowel tokens of the sentence fade in at their real lengths.``50%`((s) => {
      s.play(
        m.FadeIn(vowelName),
        m.LaggedStart(...vowels[0].submobjects.map((box) => m.FadeIn(box)), { lagRatio: 0.4 }),
      );
    }),
    say`The checkpoint of this video, run six, keeps the vowel rule off.`,
    say`Then each score becomes one if it is above zero, and zero if not.`,

    paragraph`After hard_prosody, the rest of the path gets voicing as zero or one. The samples module keeps the plan and overrides only that voicing before the head, so one edit can set it for every frame, and the pitch curve then shows the pitch that the model has for every frame.`({
      sources: ["../src/aula_voice/model.py", "../docs/model.md", "01-how-speech-is-made/curves.json", "01-how-speech-is-made/notes.md", "../src/aula_voice/samples.py"],
    }),
    say`We override that zero or one before the head. Set every frame to voiced.`,
    show`The vowel boxes and the plain teal bar leave. A new teal bar fills the whole row from left to right, under the grey reference curve.``50%`((s) => {
      s.play(m.FadeOut(vowels, vowelName, plainBar));
      s.play(m.GrowFromEdge(allBar, m.LEFT));
    }),
    say`The model has a pitch for every frame, so the curve is now drawn on every frame.`,
    show`A new amber curve draws over the grey one, from left to right. It follows the grey curve where that exists and also crosses its gaps, over the whole axis.``60%`((s) => {
      s.play(m.Create(allCurve));
    }),
    say`Here is the sample with every frame voiced.`,
    embed`The sample with every frame voiced, main-voicing-all.wav, 2.7 seconds long, plays while the picture holds its full teal bar and its amber pitch curve.`("samples/main-voicing-all.wav"),
    say`Now set every frame to unvoiced, vowels too.`,
    show`The full teal bar fades out of the voicing row.``50%`((s) => {
      s.play(m.FadeOut(allBar));
    }),
    say`The bar and the curve are gone.`,
    show`The amber curve and the grey plain curve fade out. The pitch row and the voicing row are empty.``50%`((s) => {
      s.play(m.FadeOut(allCurve, greyCurve));
    }),
    say`Here is the sample with every frame unvoiced.`,
    embed`The sample with every frame unvoiced, main-voicing-none.wav, 2.7 seconds long, plays while the picture holds the pitch row and the voicing row empty: no bar and no curve for this sample.`("samples/main-voicing-none.wav"),

    paragraph`In this sentence, both voicing edits move the mel distance less than a flat pitch does.`({
      sources: [
        "01-how-speech-is-made/notes.md",
        "01-how-speech-is-made/curves.json",
        "../src/aula_voice/samples.py",
        "../src/aula_voice/config.py",
      ],
    }),
    say`To compare two samples, we use the mel distance.`,
    show`The grey plain curve and the grey plain bar fade back into the empty rows.``25%`((s) => {
      s.play(m.FadeIn(greyCurve, greyBar));
    }),
    say`In each frame, we measure how loud the sound is in each band of frequencies.`,
    say`We compare each band with the plain sample.`,
    show`The grey plain curve and the grey plain bar shrink into one tall thin grey line at zero, and the rows, labels and baselines of the last picture leave.``25%`((s) => {
      s.play(
        m.FadeOut(pitchBase, voiceBase, pitchName, voiceName),
        m.ReplacementTransform(m.VGroup(greyCurve, greyBar), zeroMark),
      );
    }),
    say`The mel distance is the average size of these gaps.`,
    show`A horizontal axis grows to the right from the foot of the grey line, named mel distance, and the names of three empty rows fade in beside the line: all voiced, none voiced, flat pitch.``25%`((s) => {
      s.play(m.GrowFromEdge(axis, m.LEFT), m.FadeIn(axisName, ...names));
    }),
    say`All voiced is zero point one zero.`,
    show`A teal bar grows from zero in the first row, to the real length of 0.10, and its value fades in at its end.``50%`((s) => {
      s.play(m.GrowFromEdge(bars[0], m.LEFT));
      s.play(m.FadeIn(values[0]));
    }),
    say`None voiced is also zero point one zero on this checkpoint and sentence.`,
    show`A teal bar of the same length grows in the second row, to 0.10, on the same scale, and its value fades in at its end.``50%`((s) => {
      s.play(m.GrowFromEdge(bars[1], m.LEFT));
      s.play(m.FadeIn(values[1]));
    }),
    say`A flat pitch, the edit of the last chapter, is zero point four six.`,
    show`A longer amber bar grows in the third row, to 0.46, and its value fades in at its end. It is longer than both teal bars.``50%`((s) => {
      s.play(m.GrowFromEdge(bars[2], m.LEFT));
      s.play(m.FadeIn(values[2]));
    }),
    say`In this sentence, voicing moves the mel distance less than a flat pitch does.`,
    show`A thin amber line grows up from the end of the flat pitch bar, through the two teal rows. Both teal bars end to the left of it.``25%`((s) => {
      s.play(m.Create(flatGuide));
    }),
    say`This is measured on this checkpoint, not a claim about voicing.`,
    ];
  },
});
