import { AulaSeries } from "@beff/aula";

import howSpeechIsMade from "./how-speech-is-made/index.ts";
import theBody from "./the-body/index.ts";

/** The aula-voice explainer videos, in order. */
export default AulaSeries({
  id: "aula-voice",
  title: "aula-voice",
  videos: [howSpeechIsMade, theBody],
});
