import { defineChapter, say, show } from "@beff/aula";

import { paragraph } from "./kit.ts";

export default defineChapter({
  heading: "The head",
  metaphor: "a machine that makes a wave.",
  rows: () => [
    paragraph`Stub: replace this file.`({ sources: ["how-speech-is-made/notes.md"] }),
    say`Stub.`,
    show`nothing yet``25%`,
  ],
});
