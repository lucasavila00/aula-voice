import { defineChapter, say, show } from "@beff/aula";

import { paragraph } from "./kit.ts";

export default defineChapter({
  heading: "In short",
  metaphor: "the objects of the video side by side.",
  rows: () => [
    paragraph`Stub: replace this file.`({ sources: ["recap"] }),
    say`Stub.`,
    show`nothing yet``25%`,
  ],
});
