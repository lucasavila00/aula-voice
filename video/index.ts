import { AulaSeries } from "@beff/aula";

import howSpeechIsMade from "./01-how-speech-is-made/index.ts";
import theBody from "./02-the-body/index.ts";
import theHead from "./03-the-head/index.ts";
import learningAndShipping from "./04-learning-and-shipping/index.ts";
import insideTheHead from "./05-inside-the-head/index.ts";

/** The aula-voice explainer videos, in order. `aula web .` reads this file. */
export default AulaSeries({
  id: "aula-voice",
  title: "aula-voice",
  videos: [howSpeechIsMade, theBody, theHead, learningAndShipping, insideTheHead],
});
