import { AulaChapter, embed, m, say, show } from "@beff/aula";
import { paragraph } from "@beff/aula-method";

import { type Box, DIM, FAINT, label, TOKEN } from "../shared/look.ts";
import equalClip from "../shared/samples/main-durations-equal.wav";
import plainClip from "../shared/samples/main-plain.wav";
import { equalLengths, evenStrip, plain, strip, VIEW, xAt } from "../shared/speech.ts";

const STRIP: Box = { left: -6.4, right: 6.4, bottom: 0.9, top: 1.7 };
const ZOOM: Box = { left: -6, right: 6, bottom: 0, top: 1.3 };
/** The tokens of "fresh": frames 44 to 64. */
const FRESH = plain.tokens.slice(16, 21).map((t) => ({ ...t, start: t.start - 44 }));

export default AulaChapter({
  id: "a-length-for-each-sound",
  heading: say`A length for each sound`,
  metaphor: "the strip of tokens stretches into a time line: a wide tile is a long sound.",
  camera: "drift",
  timeline: () => {
    const row = evenStrip(plain.tokens, STRIP);
    const timed = strip(plain.tokens, STRIP);
    const whole = strip(plain.tokens, STRIP);
    const equal = strip(equalLengths.tokens, STRIP);
    const zoom = strip(FRESH, ZOOM, 20);
    const symbols = m.VGroup(
      ...FRESH.map((t) =>
        m.Text(t.symbol ?? "", { fontSize: 60 }).moveTo([xAt(ZOOM, t.start + t.frames / 2, 20), 0.65]),
      ),
    );
    const cuts = m.VGroup(
      ...Array.from({ length: 21 }, (_, i) =>
        m.Line([xAt(ZOOM, i, 20), -0.15], [xAt(ZOOM, i, 20), -0.5], { color: DIM, strokeWidth: 3 }),
      ),
    );
    const one = m.VGroup(
      m.Rectangle({ width: 0.6, height: 0.35, strokeWidth: 0, color: "#FFFFFF" })
        .setFill("#FFFFFF", { opacity: 0.8 })
        .moveTo([xAt(ZOOM, 0.5, 20), -0.325]),
      label("12.5 ms", "#FFFFFF").moveTo([-5.3, -0.95]),
    );
    const five = label("5 frames", TOKEN).moveTo([xAt(ZOOM, 17.5, 20), -0.95]);
    const seconds = m.VGroup(
      m.Line([xAt(STRIP, 4), 0.3], [xAt(STRIP, 157), 0.3], { color: FAINT, strokeWidth: 3 }),
      ...[0, 1].map((n) => m.Line([xAt(STRIP, 4 + n * 80), 0.15], [xAt(STRIP, 4 + n * 80), 0.45], { color: DIM })),
      label("0 s").moveTo([xAt(STRIP, 4), -0.2]),
      label("1 s").moveTo([xAt(STRIP, 84), -0.2]),
    );
    const own = label("the model's lengths", TOKEN).moveTo([0, 2.3]);
    const same = label("equal lengths", TOKEN).moveTo([0, 2.3]);
    let ghost: m.Mobject;
    return [
      paragraph`The model predicts a length for each token, and the strip becomes a time line.`({
        sources: ["../README.md", "../src/aula_voice/model.py", "shared/curves.json"],
      }),
      say`A strip of tokens has an order, and no time yet.`,
      show`the strip of 47 tiles, all of one width, comes in``40%`((s) => {
        s.play(m.FadeIn(row));
      }),
      say`The model predicts a length for each token, and the strip stretches into a time line.`,
      show`each tile moves to its real length: some grow wide and some shrink``70%`((s) => {
        s.play(m.ReplacementTransform(row, timed, { runTime: 2 }));
      }),

      paragraph`Lengths are whole frames of 12.5 ms.`({
        sources: ["../README.md", "../src/aula_voice/model.py", "shared/curves.json"],
      }),
      say`The unit of length is the frame, twelve and a half milliseconds.`,
      show`the five tiles of "fresh" grow out of the strip, over a ruler of twenty frames, and one frame lights up``60%`((s) => {
        const part = m.VGroup(...timed.split().slice(16, 21));
        const rest = m.VGroup(...timed.split().slice(0, 16), ...timed.split().slice(21));
        s.play(m.FadeOut(rest), m.ReplacementTransform(part, zoom), m.FadeIn(symbols));
        s.play(m.Create(cuts), m.FadeIn(one));
      }),
      say`Each token gets a whole number of them, and at least one.`,
      show`the borders of the tiles drop down onto the marks of the ruler``50%`((s) => {
        const drops = FRESH.map((t) =>
          m.Line([xAt(ZOOM, t.start, 20), 1.3], [xAt(ZOOM, t.start, 20), -0.5], { color: TOKEN, strokeWidth: 5 }),
        );
        s.play(m.Create(m.VGroup(...drops)));
      }),
      say`The last sound of fresh takes five frames.`,
      show`the last tile fills, and its five frames get a count``50%`((s) => {
        const last = zoom.split()[4];
        if (!last) throw new Error("fresh has five tiles");
        s.play(last.animate.setFill(TOKEN, { opacity: 0.6 }), m.FadeIn(five));
      }),

      paragraph`Eighty frames are one second.`({ sources: ["../src/aula_voice/samples.py", "shared/curves.json"] }),
      say`Eighty frames make one second, and the whole sentence takes about two.`,
      show`the picture goes back to the whole strip, over a ruler with 0 and 1 second``50%`((s) => {
        s.fadeAll();
        s.play(m.FadeIn(whole), m.FadeIn(seconds));
      }),
      say`The next clip plays the sentence with these lengths.`,
      show`the name of the strip comes in above it``40%`((s) => {
        s.play(m.FadeIn(own));
      }),
      embed`the plain clip plays over the strip`(plainClip),

      paragraph`Other lengths move every sound to another time.`({
        sources: ["../src/aula_voice/samples.py", "shared/curves.json"],
      }),
      say`Now give every token between the ends almost the same length.`,
      show`the strip leaves a grey copy below, and its tiles move to equal widths``60%`((s) => {
        ghost = whole.copy().setColor(DIM).shift([0, -2.2]);
        s.play(m.FadeOut(own, seconds), m.FadeIn(ghost));
        s.play(m.ReplacementTransform(whole, equal), m.FadeIn(same));
      }),
      say`The total stays the same, and the words land at other times.`,
      show`lines join the first tile of each word in the two strips, and they lean``60%`((s) => {
        const starts = plain.tokens.flatMap((t, i) => (t.symbol === " " ? [i + 1] : []));
        const links = starts.map((i) => {
          const to = xAt(STRIP, plain.tokens[i]?.start ?? 0, VIEW);
          const from = xAt(STRIP, equalLengths.tokens[i]?.start ?? 0, VIEW);
          return m.Line([from, 0.85], [to, -0.45], { color: TOKEN, strokeWidth: 4 });
        });
        s.play(m.Create(m.VGroup(...links)));
      }),
      say`This is the sentence with equal lengths.`,
      embed`the clip with equal lengths plays over the two strips`(equalClip),
    ];
  },
});
