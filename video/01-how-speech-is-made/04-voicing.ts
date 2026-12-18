import { AulaChapter, embed, m, say, show } from "@beff/aula";

import {
  DIM,
  INK,
  baseline,
  frames,
  paragraph,
  pitchCurve,
  sample,
  tokenStrip,
  voicingBar,
  type Box,
} from "./kit.ts";
import mainPlainWav from "./samples/main-plain.wav";
import mainVoicingAllWav from "./samples/main-voicing-all.wav";
import mainVoicingNoneWav from "./samples/main-voicing-none.wav";

/** The symbols of the vowel tokens of the sentence (the length mark is not a vowel token). */
const VOWELS = new Set(["i", "ə", "ɛ", "ɒ"]);

function label(text: string, x: number, y: number, color: m.Color = DIM, fontSize = 28): m.Mobject {
  const t = m.Text(text, { fontSize, color });
  return t.moveTo([x + t.width / 2, y]);
}

export default AulaChapter({
  id: "voicing",
  heading: say`Voicing`,
  metaphor: "a switch under each frame: the pitch line is drawn only where the switch is on.",
  camera: "off",
  timeline: () => {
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
    const allBar = voicingBar(all.voiced, voiceBox, total);
    const allCurve = pitchCurve(all.hz, pitchBox, total);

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

    return [
      paragraph`Voicing is a yes or no for each frame, and the gaps in the pitch curve come from it.`({
        sources: [
          "01-how-speech-is-made/notes.md",
          "01-how-speech-is-made/curves.json",
          "../src/aula_voice/model.py",
          "../src/aula_voice/samples.py",
        ],
      }),
      say`Here is the pitch curve of one sentence in the plain sample, with no edit.`,
      show`The amber pitch curve of the plain sample draws from left to right on its octave axis, in a box with a faint baseline row under it. It is in nine pieces, one of them a single frame, with gaps between them.``50%`((s) => {
        s.play(m.FadeIn(pitchBase, voiceBase, pitchName), m.Create(plainCurve));
      }),
      say`The gaps in it come from voicing, a yes or no for each frame.`,
      show`In the row under the curve, a teal bar grows in each stretch of voiced frames, left to right. Each bar sits under one piece of the amber curve, and each gap of the curve sits over an empty stretch of the row.``25%`((s) => {
        s.play(
          m.FadeIn(voiceName),
          m.LaggedStart(...plainBar.submobjects.map((bar) => m.GrowFromEdge(bar, m.LEFT)), { lagRatio: 0.3 }),
        );
      }),

      paragraph`The pitch curve is drawn only on the voiced frames of the plain sample.`({
        sources: [
          "01-how-speech-is-made/notes.md",
          "01-how-speech-is-made/curves.json",
          "../src/aula_voice/model.py",
          "../src/aula_voice/samples.py",
        ],
      }),
      say`The picture draws the curve only on the yes frames, the voiced ones.`,
      show`Each amber piece of the curve and the teal bar under it light up together, from left to right, then return to their colours.``50%`((s) => {
        s.play(blinkPairs(plainCurve, plainBar));
      }),
      say`Here is the plain sample.`,
      embed`The plain sample, main-plain.wav, 2.7 seconds long, plays while the picture holds its pitch curve and its voicing bar.`(mainPlainWav),

      paragraph`The same model that predicts pitch also predicts a voiced yes or no for each frame. There is no rule that forces vowel frames to be voiced.`({
        sources: ["../src/aula_voice/model.py", "../src/aula_voice/config.py", "../docs/model.md", "01-how-speech-is-made/notes.md", "../src/aula_voice/samples.py"],
      }),
      say`The same model that predicts pitch also predicts a voiced yes or no for each frame.`,
      show`The amber pitch curve turns grey, as the reference, and the teal bar stays: the picture is about voicing.``25%`((s) => {
        s.play(m.ReplacementTransform(plainCurve, greyCurve));
      }),
      say`The vowel tokens of the sentence sit under the bar. No rule forces them to be voiced.`,
      show`Under the teal bar, the violet boxes of the vowel tokens of the sentence fade in at their real lengths.``50%`((s) => {
        s.play(
          m.FadeIn(vowelName),
          m.LaggedStart(...vowels[0].submobjects.map((box) => m.FadeIn(box)), { lagRatio: 0.4 }),
        );
      }),

      paragraph`We keep the plan and override only that voicing before the head, so one edit can set it for every frame, and the pitch curve then shows the pitch that the model has for every frame.`({
        sources: [
          "../src/aula_voice/model.py",
          "../docs/model.md",
          "01-how-speech-is-made/curves.json",
          "01-how-speech-is-made/notes.md",
          "../src/aula_voice/samples.py",
        ],
      }),
      say`We override that yes or no before the head. Set every frame to voiced.`,
      show`The vowel boxes and the plain teal bar leave. A new teal bar fills the whole row from left to right, under the grey reference curve.``50%`((s) => {
        s.play(m.FadeOut(vowels, vowelName, plainBar));
        s.play(m.GrowFromEdge(allBar, m.LEFT));
      }),
      say`The model has a pitch for every frame, so the curve now runs with no gaps.`,
      show`A new amber curve draws over the grey one, from left to right. It follows the grey curve where that exists and also crosses its gaps, over the whole axis.``60%`((s) => {
        s.play(m.Create(allCurve));
      }),

      paragraph`The all-voiced override moves the wave only a little: its mel distance from the plain sample — a measured distance between two spectrograms — is about 0.10. Then the override sets every frame unvoiced.`({
        sources: [
          "../src/aula_voice/model.py",
          "../docs/model.md",
          "01-how-speech-is-made/curves.json",
          "01-how-speech-is-made/notes.md",
          "../src/aula_voice/samples.py",
        ],
      }),
      say`Here is the sample with every frame voiced.`,
      embed`The sample with every frame voiced, main-voicing-all.wav, 2.7 seconds long, plays while the picture holds its full teal bar and its amber pitch curve.`(mainVoicingAllWav),
      say`Its mel distance from the plain sample — a measured spectrogram distance — is about one tenth.`,
      show`A short note under the rows: mel distance ≈ 0.10.``25%`((s) => {
        const tip = m.Text("mel distance ≈ 0.10", { fontSize: 22, color: "#808C98" }).moveTo([0, -2.8]);
        s.play(m.FadeIn(tip));
      }),
      say`Now set every frame to unvoiced.`,
      show`The full teal bar fades out of the voicing row.``50%`((s) => {
        s.play(m.FadeOut(allBar));
      }),
      say`The bar and the curve are gone.`,
      show`The amber curve and the grey plain curve fade out. The pitch row and the voicing row are empty.``50%`((s) => {
        s.play(m.FadeOut(allCurve, greyCurve));
      }),

      paragraph`The all-unvoiced override also has a mel distance of about 0.10, much smaller than a pitch override.`({
        sources: [
          "../src/aula_voice/model.py",
          "../docs/model.md",
          "01-how-speech-is-made/curves.json",
          "01-how-speech-is-made/notes.md",
          "../src/aula_voice/samples.py",
        ],
      }),
      say`Here is the sample with every frame unvoiced.`,
      embed`The sample with every frame unvoiced, main-voicing-none.wav, 2.7 seconds long, plays while the picture holds the pitch row and the voicing row empty: no bar and no curve for this sample.`(mainVoicingNoneWav),
      say`Its mel distance from the plain sample is also about one tenth. So a voicing override barely moves the wave, unlike a pitch override.`,
    ];
  },
});
