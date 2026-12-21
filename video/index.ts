import { AulaSeries } from "@beff/aula";

import howSpeechIsMade from "./how-speech-is-made/index.ts";
import learningAndShipping from "./learning-and-shipping/index.ts";
import theBody from "./the-body/index.ts";
import theHead from "./the-head/index.ts";

/** The aula-voice explainer videos, in order. */
export default AulaSeries({
  id: "aula-voice",
  title: "aula-voice",
  videos: [howSpeechIsMade, theBody, theHead, learningAndShipping],
});
