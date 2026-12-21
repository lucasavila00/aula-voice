import { AulaChapter, m, say, show } from "@beff/aula";
import { paragraph } from "@beff/aula-method";

import { type Box, DIM, label, midY, PITCH, TOKEN } from "../shared/look.ts";
import { frameX, grid, head, sentenceWave, SPAN } from "./frame.ts";

const CELL = 0.16;
const ROW: Box = { left: -6.2, right: 6.2, bottom: -1.7, top: 0.3 };

export default AulaChapter({
  id: "eight-blocks",
  heading: say`Eight blocks`,
  metaphor: "a block of cells that opens wide, closes again, and falls back onto itself.",
  camera: "push-in",
  timeline: () => {
    const body = grid(head.input.embedded, [-4.2, 0.6], CELL, 16);
    const source = grid(head.input.source_in, [4.2, 0.6], CELL, 16, PITCH);
    const bodyName = label("from the body", TOKEN).moveTo([-4.2, -1.1]);
    const sourceName = label("from the source", PITCH).moveTo([4.2, -1.1]);
    const joined = grid(head.input.block_input, [0, 0.6], CELL, 16);
    const count = label("256", TOKEN, 36).moveTo([0, -1.1]);
    const others = m.VGroup(
      ...[0, 1, 2, 4, 5, 6].map((i) =>
        grid(head.block.input_neighbours[i] ?? [], [(i - 3) * 1.85, 0.6], 0.1, 16),
      ),
    );
    const small = grid(head.block.input_neighbours[3] ?? [], [0, 0.6], 0.1, 16);
    const mixed = grid(head.block.normed, [0, 0.6], CELL, 16);
    const wide = grid(head.block.expanded, [0, 0.6], CELL, 16);
    const wideCount = label("768", TOKEN, 36).moveTo([0, -1.1]);
    const change = grid(head.block.change, [-2.6, 0.6], CELL, 16);
    const input = grid(head.block.input, [2.6, 0.6], CELL, 16);
    const plus = label("+", "#FFFFFF", 56).moveTo([0, 0.6]);
    const changeName = label("change", TOKEN).moveTo([-2.6, -1.1]);
    const inputName = label("what came in", TOKEN).moveTo([2.6, -1.1]);
    const result = grid(head.block.output, [0, 0.6], CELL, 16);
    const dots = m.VGroup(
      ...Array.from({ length: 8 }, (_, i) => m.Square({ sideLength: 0.45, color: DIM, strokeWidth: 3 }).moveTo([-2.8 + i * 0.8, 2.4])),
    );
    const sound = sentenceWave(ROW, head.curves.peak, DIM);
    const width = (ROW.right - ROW.left) / SPAN;
    const at = (frame: number) => frameX(ROW, frame) + width / 2;
    const reach = head.curves.reach.map((share, frame) => ({ share, frame })).filter(({ share }) => share > 0.004);
    const hill = m.VGroup(
      ...reach.map(({ share, frame }) => {
        const height = share * 1.3;
        const bar = m.Rectangle({ width: width * 0.8, height, strokeWidth: 0, color: TOKEN });
        return bar.setFill(TOKEN, { opacity: 0.95 }).moveTo([at(frame), 0.45 + height / 2]);
      }),
    );
    const left = at(head.settings.field_first);
    const right = at(head.settings.field_last);
    const field = m
      .Rectangle({ width: right - left + width, height: 2.3, color: TOKEN, strokeWidth: 3 })
      .setFill(TOKEN, { opacity: 0.12 })
      .moveTo([(left + right) / 2, midY(ROW)]);
    return [
      paragraph`The head joins the numbers of the body and the source into 256 numbers.`({
        sources: ["../src/aula_voice/model.py", "the-head/head.json"],
      }),
      say`Now the head brings the two together, the numbers of the body and the source.`,
      show`a square of blue cells comes in at the left and a square of amber cells at the right``50%`((s) => {
        s.play(m.FadeIn(body, bodyName, { shift: m.RIGHT }));
        s.play(m.FadeIn(source, sourceName, { shift: m.LEFT }));
      }),
      say`It adds them into one list of two hundred fifty-six numbers for the frame.`,
      show`the two squares move into each other in the middle and become one blue square``50%`((s) => {
        s.play(m.FadeOut(bodyName, sourceName), m.ReplacementTransform(body, joined), m.FadeOut(source, { shift: [-4.2, 0] }));
        s.play(m.FadeIn(count));
      }),

      paragraph`A block mixes near frames, opens the list to 768 numbers, and closes it.`({
        sources: ["../README.md", "../src/aula_voice/model.py", "the-head/head.json"],
      }),
      say`A block first mixes the frame with its three neighbours on each side.`,
      show`six more squares come in around it, and all seven slide into the middle one``60%`((s) => {
        s.play(m.FadeOut(count), m.ReplacementTransform(joined, small), m.FadeIn(others));
        s.play(
          ...others.split().map((o) => m.FadeOut(o, { shift: [-o.getCenter()[0], 0] })),
          m.ReplacementTransform(small, mixed),
        );
      }),
      say`It opens the list to three times its size,`,
      show`the square opens to a band three times as wide, with its count under it``40%`((s) => {
        s.play(m.ReplacementTransform(mixed, wide), m.FadeIn(wideCount));
      }),
      say`and closes it again to a small change.`,
      show`the band closes into a square that moves to the left``40%`((s) => {
        s.play(m.ReplacementTransform(wide, change), m.ReplacementTransform(wideCount, changeName));
      }),

      paragraph`The block adds the change to its input.`({
        sources: ["../src/aula_voice/model.py", "the-head/head.json"],
      }),
      say`The numbers that came in are still there.`,
      show`the square that came in stands at the right, with a plus between the two``40%`((s) => {
        s.play(m.FadeIn(input, inputName, plus));
      }),
      say`The block adds the change to them, so each block only corrects the last one.`,
      show`the two squares join into one in the middle``50%`((s) => {
        s.play(m.FadeOut(plus, changeName, inputName, change), m.ReplacementTransform(input, result));
      }),

      paragraph`Eight blocks let one frame read 27 frames on each side, about a third of a second.`({
        sources: ["../src/aula_voice/model.py", "the-head/head.json"],
      }),
      say`Eight blocks do this, one after the other.`,
      show`a row of eight small boxes comes in over the square, and they fill one by one while the square pulses``50%`((s) => {
        s.play(m.FadeIn(dots));
        s.play(m.LaggedStart(...dots.split().map((d) => d.animate.setFill(TOKEN, { opacity: 0.8 })), { lagRatio: 0.4 }), {
          runTime: 2,
        });
      }),
      say`After the last one, the frame can read twenty-seven frames on each side.`,
      show`the grey wave of the sentence comes in, with a wide blue window around the vowel``50%`((s) => {
        s.play(m.FadeOut(result, dots), m.FadeIn(sound));
        s.play(m.GrowFromCenter(field));
      }),
      say`In this vowel, most of the effect comes from the nearest ten.`,
      show`blue bars grow over the window: a hill that is high at the vowel and flat at the ends``50%`((s) => {
        s.play(m.LaggedStart(...hill.split().map((b) => m.GrowFromEdge(b, m.DOWN)), { lagRatio: 0.05 }));
      }),
    ];
  },
});
