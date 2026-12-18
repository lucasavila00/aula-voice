import { AulaVideo, say } from "@beff/aula";

import { theme } from "./kit.ts";

export default AulaVideo({
  id: "the-body",
  title: say`The Body`,
  theme,
  music: false,
  thumbnail: () => import("./thumbnail.ts"),
  chapters: [
    () => import("./01-tokens-to-frames.ts"),
    () => import("./02-frame-transformer-a.ts"),
    () => import("./03-frame-transformer-b.ts"),
    () => import("./04-in-short.ts"),
  ],
});
