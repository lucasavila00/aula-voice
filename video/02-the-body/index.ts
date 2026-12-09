import { AulaVideo } from "@beff/aula";

import { theme } from "./kit.ts";
import tokensToFrames from "./01-tokens-to-frames.ts";
import frameTransformerA from "./02-frame-transformer-a.ts";
import frameTransformerB from "./03-frame-transformer-b.ts";
import inShort from "./04-in-short.ts";

export default AulaVideo({
  id: "the-body",
  title: "The Body",
  theme,
  music: false,
  chapters: [tokensToFrames, frameTransformerA, frameTransformerB, inShort],
});
