import { m } from "@beff/aula";
import { method } from "@beff/aula-method";

/** The root theme: the rules of the aula method, and the words that every video says in one way. */
export default m.mergeTheme(method, {
  narration: {
    lexicon: {
      aula: { say: "ow la", phonemes: { aula: "ˈWlə" } },
      Kokoro: { say: "ko ko ro", phonemes: { aula: "kˈəʊkəɹəʊ" } },
    },
  },
});
