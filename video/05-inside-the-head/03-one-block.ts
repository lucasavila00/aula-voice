import { defineChapter, say, show } from "@beff/aula";

import { paragraph } from "./kit.ts";

const NOTES = "05-inside-the-head/notes.md";
const DATA = "05-inside-the-head/head.json";
const MODEL = "../src/aula_voice/model.py";

export default defineChapter({
  heading: "Inside one block",
  metaphor: "the white channel column passes through the stations of one block, left to right, and comes out a little changed",
  camera: "breathe",
  rows: () => {
    return [
      paragraph`The trunk of the head runs from the first layer to the output layer, and its middle is a stack of eight ConvNeXt blocks.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`The trunk of the head runs from the first layer to the output layer.`,
      show`A grey span appears along the top, from a grey "first layer" box at the left to a grey "output layer" box at the right.``40%`,
      say`Its middle is a stack of eight ConvNeXt blocks, each on the two hundred fifty-six channels.`,
      show`A grey row of eight small blocks fills the middle of the span, the first one outlined in white; the white channel column of frame 66 (the real input of block 1) stands below the first layer box.``40%`,

      paragraph`The first step of a block is a depthwise convolution, in which each channel mixes only its own seven frames.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`The first step of a block is a depthwise convolution, in which each channel looks only at itself, seven frames wide.`,
      show`One channel opens to the right: its seven real values over frames 63 to 69 as white dots, and its seven real kernel weights as thin white bars under them; the products add into one white dot.``100%`,

      paragraph`A layer norm shifts and scales the two hundred fifty-six values to one common scale.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`A layer norm then shifts and scales the two hundred fifty-six values to one common scale.`,
      show`A short white column (the real output of the depthwise step) appears, and stretches into a longer column (the real output of the layer norm).``50%`,

      paragraph`A linear layer expands the column to seven hundred sixty-eight values, and a GELU keeps mostly the positive ones.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`Next, a linear layer expands the column to seven hundred sixty-eight values.`,
      show`A taller white column of 768 ticks (the real output of the linear layer, long ticks on both sides) grows to the right of the normed column.``50%`,
      say`A GELU keeps the positive values and pushes the negative ones close to zero, so only seventeen percent stay above one hundredth.`,
      show`The left (negative) ticks of the 768 column shrink to near zero (the real values after the GELU), and the ticks at or below 0.01 turn grey; the white ticks that stay are the 17 percent.``50%`,

      paragraph`A second linear layer projects the values back to two hundred fifty-six channels, and mixes the channels within one frame.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`A second linear layer projects them back to two hundred fifty-six channels. This step mixes the channels within one frame.`,
      show`The 768 column funnels into a new white column of 256 ticks (the real output of the projection).``50%`,

      paragraph`Each channel is scaled by its own learned gamma, and the block adds this small change to its input.`({
        sources: [NOTES, DATA, MODEL],
      }),
      say`The block then multiplies each channel of the result by its own learned scale, gamma.`,
      show`The projected column shrinks, channel by channel, into a short column (the real change: gamma times the projection).``50%`,
      say`The block adds this change to its input, and for our frame the change is about one fifth as long as the input.`,
      show`The change column slides back onto the input column at the left, which becomes the real output of block 1; two grey bars under it compare the lengths 1.36 and 7.32.``60%`,
    ];
  },
});
