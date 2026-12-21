import { AulaChapter, m, say, show } from "@beff/aula";
import { paragraph } from "@beff/aula-method";

import { type Box, DIM, label, TOKEN, WAVE } from "../shared/look.ts";
import { evenStrip, plain, SENTENCE, wave } from "../shared/speech.ts";

const WAVE_BOX: Box = { left: -6.2, right: 6.2, bottom: -1.6, top: 0.5 };
const EVEN_BOX: Box = { left: -6.5, right: 6.5, bottom: 0.1, top: 0.9 };

/** The tokens of "fresh": symbol and number in the token table. */
const FRESH: readonly (readonly [string, string])[] = [
  ["f", "48"],
  ["ɹ", "123"],
  ["ˈ", "156"],
  ["ɛ", "86"],
  ["ʃ", "131"],
];

export default AulaChapter({
  id: "letters-to-sounds",
  heading: say`From letters to sounds`,
  metaphor: "one word of the sentence, taken apart into tiles: a tile for each sound.",
  camera: "push-in",
  timeline: () => {
    const sentence = m.Text(SENTENCE, { fontSize: 44, t2c: { fresh: TOKEN } }).moveTo([0, 1.7]);
    const outline = wave(plain.peak, WAVE_BOX, WAVE);
    const letters = m.VGroup(
      ...["f", "r", "e", "s", "h"].map((letter, i) => m.Text(letter, { fontSize: 88 }).moveTo([-2.8 + i * 1.4, 1.9])),
    );
    const symbols = m.VGroup(
      ...["f", "ɹ", "ɛ", "ʃ"].map((symbol, i) =>
        m.Text(symbol, { fontSize: 88, color: TOKEN }).moveTo([[-2.8, -1.4, 0, 2.1][i] ?? 0, -0.3]),
      ),
    );
    const links = m.VGroup(
      ...(
        [
          [-2.8, -2.8],
          [-1.4, -1.4],
          [0, 0],
          [1.4, 2.0],
          [2.8, 2.2],
        ] as const
      ).map(([from, to]) => m.Line([from, 1.25], [to, 0.4], { color: DIM, strokeWidth: 3 })),
    );
    const tiles = m.VGroup(
      ...FRESH.map((_, i) => {
        const square = m.Square({ sideLength: 1.5, color: TOKEN, strokeWidth: 3 });
        return square.setFill(TOKEN, { opacity: 0.2 }).moveTo([-3.4 + i * 1.7, 0.9]);
      }),
    );
    const marks = m.VGroup(
      ...FRESH.map(([symbol], i) => m.Text(symbol, { fontSize: 72 }).moveTo([-3.4 + i * 1.7, 0.9])),
    );
    const numbers = m.VGroup(
      ...FRESH.map(([, id], i) => label(id, TOKEN, 36).moveTo([-3.4 + i * 1.7, -0.35])),
    );
    const even = evenStrip(plain.tokens, EVEN_BOX);
    const count = label("47 tokens", TOKEN, 36).moveTo([0, -0.6]);
    return [
      paragraph`A model turns a written sentence into a sound wave.`({ sources: ["../README.md"] }),
      say`This video follows one sentence from its letters to its sound.`,
      show`the sentence is written at the top of the frame``60%`((s) => {
        s.play(m.Write(sentence));
      }),
      say`A small model speaks it, and this is the wave that it makes.`,
      show`the wave of the sentence grows from left to right under the text``70%`((s) => {
        s.play(m.Create(outline, { runTime: 2 }));
      }),

      paragraph`The front end writes each word as phonemes, one symbol for each sound.`({
        sources: ["../README.md", "../docs/model.md"],
      }),
      say`Before the model starts, a text program rewrites each word as phonemes.`,
      show`the sentence and the wave leave, and the five letters of "fresh" grow large out of the blue word``60%`((s) => {
        s.play(m.FadeOut(outline), m.FadeTransform(sentence, letters));
      }),
      say`A phoneme is one symbol for one sound.`,
      show`lines go down from f, r and e to one blue symbol each``70%`((s) => {
        s.play(m.Create(m.VGroup(...links.split().slice(0, 3))));
        s.play(m.FadeIn(m.VGroup(...symbols.split().slice(0, 3)), { shift: m.mul(m.DOWN, 0.3) }));
      }),
      say`The last two letters of fresh make a single sound, so they share one symbol.`,
      show`the lines from s and h meet at one symbol``50%`((s) => {
        s.play(m.Create(m.VGroup(...links.split().slice(3))));
        s.play(m.FadeIn(m.VGroup(...symbols.split().slice(3)), { shift: m.mul(m.DOWN, 0.3) }));
      }),

      paragraph`Tokens are the phonemes, the stress marks, the marks and the spaces, each as a number.`({
        sources: ["../docs/model.md", "../src/aula_voice/text.py", "the-body/body.json"],
      }),
      say`The model reads tokens, and each phoneme is one token.`,
      show`the letters leave, and each symbol moves into a blue tile``60%`((s) => {
        const [f, r, e, sh] = symbols.split();
        const [tf, tr, , te, tsh] = marks.split();
        if (!f || !r || !e || !sh || !tf || !tr || !te || !tsh) throw new Error("fresh has four phonemes");
        const [a, b, , c, d] = tiles.split();
        if (!a || !b || !c || !d) throw new Error("fresh has five tiles");
        s.play(
          m.FadeOut(letters, links),
          m.ReplacementTransform(f, tf),
          m.ReplacementTransform(r, tr),
          m.ReplacementTransform(e, te),
          m.ReplacementTransform(sh, tsh),
          m.FadeIn(a, b, c, d),
        );
      }),
      say`A stress mark is a token too, and so is each space.`,
      show`the fifth tile, with the small stress mark, drops into the gap before the vowel``40%`((s) => {
        const mark = marks.split()[2];
        const square = tiles.split()[2];
        if (!mark || !square) throw new Error("fresh has a stress mark");
        s.play(m.FadeIn(m.VGroup(square, mark), { shift: m.DOWN }));
      }),
      say`For the model, each one is a number in a fixed table.`,
      show`the table number of each token appears under its tile``50%`((s) => {
        s.play(m.LaggedStart(...numbers.split().map((n) => m.FadeIn(n)), { lagRatio: 0.2 }));
      }),

      paragraph`The whole sentence is a strip of 47 tokens, with a blank token at each end.`({
        sources: ["../docs/model.md", "the-body/body.json"],
      }),
      say`The whole sentence becomes a strip of forty-seven tokens.`,
      show`the five tiles shrink into their places in a long strip of 47 equal tiles, with the count under it``50%`((s) => {
        const own = m.VGroup(...even.split().slice(16, 21));
        const rest = m.VGroup(...even.split().slice(0, 16), ...even.split().slice(21));
        s.play(m.FadeOut(numbers, marks), m.ReplacementTransform(tiles, own));
        s.play(m.FadeIn(rest), m.FadeIn(count));
      }),
      say`A blank token at each end marks where the speech starts and stops.`,
      show`the grey tiles at the two ends jump up and settle back``40%`((s) => {
        const ends = m.VGroup(...even.split().slice(0, 1), ...even.split().slice(-1));
        s.play(ends.animate.shift([0, 0.5]));
        s.play(ends.animate.shift([0, -0.5]));
      }),
    ];
  },
});
