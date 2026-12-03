// The aula side of scripts/word_lag.py (issue #70): aula's own code gives the word times.
//
// Run it with Node 24 or newer (it strips the TypeScript types) on a checkout of aula with its
// packages installed (pnpm install):
//
//     node scripts/word_lag.mjs AULA_CHECKOUT AVW_FILE < items.jsonl > aula.jsonl
//
// Each input line is one item: {key, text, phonemes, ids, durations, speed, student, wav}. `ids`
// and `durations` include the two pad tokens; the durations are in frames of 300 samples.
// For each item, this script:
// - phonemizes the text with aula's phonemizer (misaki) and tells if it gives `phonemes`;
// - with `student`, runs the pinned aula-voice model (AVW_FILE, on aula's engine) on `ids` at
//   `speed`, writes its audio (the pads included) to `wav`, and uses its durations;
// - gives the time of each word as aula gives it now (`layout` of aula-voice.ts, then
//   `timesOfWords` of tokens.ts), in seconds from the start of the cut audio (`head`);
// - gives the tokens of each word: the same alignment, with the index of each token (in `ids`) as
//   its time. word_lag.py makes the times of other rules from these tokens;
// - for a check, calls aula's `timeAulaVoice` with a model that gives these durations, when the
//   text is one batch with the same tokens. Its word times must be the same as `aula`.

import { readFileSync, writeFileSync } from "node:fs";
import readline from "node:readline";

const [aula, avw] = process.argv.slice(2);
if (!aula || !avw) throw new Error("usage: node word_lag.mjs AULA_CHECKOUT AVW_FILE < items.jsonl");
const src = `${aula}/packages/aula-narration/src/`;
const { britishPhonemizer } = await import(`${src}phonemize.ts`);
const { KOKORO_VOCAB } = await import(`${src}vocab.ts`);
const { timesOfWords, tokenize } = await import(`${src}tokens.ts`);
const { timeAulaVoice, MAX_TOKENS } = await import(`${src}aula-voice.ts`);
const { aulaVoiceModel } = await import(`${src}aula-voice-tts.ts`);
const { wav } = await import(`${src}wav.ts`);

const HOP = 300;
const RATE = 24_000;
const LEAD = 16;
const phonemize = britishPhonemizer(new Set(KOKORO_VOCAB.keys()));
let student = null;

/** `layout` of aula-voice.ts for one batch: the phoneme times from `durations`. With `index`, the
 * time of each phoneme is the index of its token in the padded ids instead. */
function timings(known, durations, index) {
  const edges = [0];
  for (let i = 0; i < durations.length; i++) edges.push(edges[i] + Number(durations[i]) * HOP);
  const head = Math.max(edges[1] - LEAD * HOP, 0);
  const tail = edges.at(-2) ?? head;
  const out = known.map((phoneme, i) =>
    index
      ? { phoneme, start: i + 1, end: i + 2 }
      : { phoneme, start: (edges[i + 1] - head) / RATE, end: (edges[i + 2] - head) / RATE },
  );
  return { out, head, tail };
}

const lines = readline.createInterface({ input: process.stdin });
for await (const line of lines) {
  if (!line.trim()) continue;
  const item = JSON.parse(line);
  const words = item.text.split(/\s+/).filter(Boolean);
  const phonemes = (await phonemize(item.text)).split(/\s+/).filter(Boolean).join(" ");
  const { ids, known } = tokenize(KOKORO_VOCAB, item.phonemes);
  const padded = [0, ...ids, 0];
  if (padded.join() !== item.ids.join()) throw new Error(`${item.key}: the token ids are not the ids of the phonemes`);
  let durations = item.durations;
  if (item.student) {
    student ??= await aulaVoiceModel(new Uint8Array(readFileSync(avw)));
    const spoken = student.speak(padded, 0, item.speed);
    durations = Array.from(spoken.durations, Number);
    writeFileSync(item.wav, wav(spoken.audio, RATE));
  }
  const { out, head, tail } = timings(known, durations, false);
  const times = await timesOfWords(phonemize, words, out);
  const tokens = await timesOfWords(phonemize, words, timings(known, durations, true).out);
  const result = {
    key: item.key,
    same_phonemes: phonemes === item.phonemes,
    words,
    durations,
    head,
    tail,
    aula: times.map((w) => [w.start, w.end]),
    tokens: tokens.map((w) => [w.start, w.end - 1]),
  };
  if (result.same_phonemes && phonemes.length <= MAX_TOKENS) {
    const fake = { durations: () => durations, speak: () => { throw new Error("no audio"); } };
    const timing = await timeAulaVoice({ model: fake, phonemize }, words, item.speed);
    result.check = timing.words.map((w) => [w.start, w.end]);
    result.check_samples = timing.samples;
  }
  process.stdout.write(`${JSON.stringify(result)}\n`);
}
