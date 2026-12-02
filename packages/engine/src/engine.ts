// The engine's JavaScript side: it reads a weight file (aula_voice.engine_weights), puts the weights
// in the WebAssembly memory, and calls the model. Everything runs on the calling thread.
//
//   const engine = await createEngine(wasmBytes, weightBytes);
//   const { audio, durations } = engine.speak(ids, { stress, voice: 1 });
//
// The same inputs give the same audio on every run: tiny-voca's noise comes from a fixed seed.

export type Kind = "tiny-voca" | "student";

/** The header of a weight file. */
export interface Header {
  kind: Kind;
  dtype: "f32" | "f16";
  config: { vocab: number; voices: number; channels: number; head_blocks?: number };
  tensors: [string, number[]][];
}

export interface SpeakOptions {
  /** tiny-voca: the stress of each token (0, 1 or 2). */
  stress?: ArrayLike<number>;
  voice?: number;
  /** 1 is as predicted; larger is faster. */
  speed?: number;
  /** tiny-voca: added to the log pitch. */
  pitchShift?: number;
  /** tiny-voca: scales the pitch movement around the mean. */
  pitchRange?: number;
  /** tiny-voca: the noise of the source [frames * 256]. Without it, the engine makes it from `seed`. */
  noise?: (frames: number) => Float32Array;
  /** tiny-voca: the seed of the noise (0 if not given). */
  seed?: number;
  /** Frames of each token to use in place of the predicted ones (the predictor still runs). */
  durations?: ArrayLike<number>;
}

export interface Speech {
  audio: Float32Array;
  /** Frames of each token, of `hop` samples. */
  durations: Int32Array;
}

interface Exports {
  memory: WebAssembly.Memory;
  alloc(bytes: number): number;
  bind(kind: number, table: number, blocks: number): void;
  hop(): number;
  begin(count: number): number;
  durations(voice: number, speed: number, given: number): number;
  durationsPointer(): number;
  noise(): number;
  audio(voice: number, pitchShift: number, pitchRange: number, noiseGiven: number, seed: number): number;
}

const MAGIC = "AVW1";
export const SAMPLE_RATE = 24000;

/** The names of the tensors of a weight file, in order (as aula_voice.engine_weights.order). */
export function tensorNames(kind: Kind, headBlocks = 8): string[] {
  const stack = (prefix: string, layers: number): string[] => {
    const names: string[] = [];
    for (let b = 0; b < layers; b++) {
      const p = `${prefix}.blocks.${b}`;
      names.push(`${p}.norm1.weight`, `${p}.norm1.bias`, `${p}.attention.qkv.weight`, `${p}.attention.qkv.bias`,
        `${p}.attention.out.weight`, `${p}.attention.out.bias`, `${p}.norm2.weight`, `${p}.norm2.bias`,
        `${p}.depthwise.weight`, `${p}.depthwise.bias`, `${p}.expand.weight`, `${p}.expand.bias`,
        `${p}.project.weight`, `${p}.project.bias`);
    }
    return [...names, `${prefix}.norm.weight`, `${prefix}.norm.bias`];
  };
  const d = "model.duration";
  const predictor = [`${d}.conv1.weight`, `${d}.conv1.bias`, `${d}.norm1.weight`, `${d}.norm1.bias`, `${d}.conv2.weight`,
    `${d}.conv2.bias`, `${d}.norm2.weight`, `${d}.norm2.bias`, `${d}.out.weight`, `${d}.out.bias`];
  const frames = ["model.frame_voices.weight", "model.frame_position.weight", "model.frame_position.bias",
    ...stack("model.prosody_stack", 2), "model.prosody_head.weight", "model.prosody_head.bias",
    "model.prosody_projection.weight", "model.prosody_projection.bias", ...stack("model.acoustic_stack", 5)];
  if (kind === "tiny-voca") {
    return ["model.tokens.weight", "model.stress.weight", "model.voices.weight", ...stack("model.encoder", 4),
      ...predictor, ...frames, "model.vocoder.harmonic.weight", "model.vocoder.harmonic.bias",
      "model.vocoder.noise.weight", "model.vocoder.noise.bias", "phone_tokens", "vowel_tokens"];
  }
  const head = ["model.head.embed.weight", "model.head.embed.bias", "model.head.norm_in.weight", "model.head.norm_in.bias"];
  for (let b = 0; b < headBlocks; b++) {
    const p = `model.head.blocks.${b}`;
    head.push(`${p}.depthwise.weight`, `${p}.depthwise.bias`, `${p}.norm.weight`, `${p}.norm.bias`, `${p}.expand.weight`,
      `${p}.expand.bias`, `${p}.project.weight`, `${p}.project.bias`, `${p}.gamma`);
  }
  head.push("model.head.norm_out.weight", "model.head.norm_out.bias", "model.head.out.weight", "model.head.out.bias");
  return ["model.tokens.weight", "model.voices.weight", ...stack("model.encoder", 4), ...predictor, ...frames, ...head,
    "vowel_tokens"];
}

/** Reads the header of a weight file. */
export function readHeader(file: ArrayBuffer): { header: Header; data: number } {
  const bytes = new Uint8Array(file);
  if (new TextDecoder().decode(bytes.subarray(0, 4)) !== MAGIC) throw new Error("not an engine weight file");
  const length = new DataView(file).getUint32(4, true);
  const header = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + length))) as Header;
  const expected = tensorNames(header.kind, header.config.head_blocks);
  const names = header.tensors.map(([name]) => name);
  if (names.join() !== expected.join()) throw new Error(`the weight file's tensors are not those of ${header.kind}`);
  return { header, data: Math.ceil((8 + length) / 16) * 16 };
}

/** fp16 bits to a float. */
function half(bits: number): number {
  const sign = bits & 0x8000 ? -1 : 1;
  const exponent = (bits >> 10) & 0x1f;
  const fraction = bits & 0x3ff;
  if (exponent === 0) return sign * fraction * 2 ** -24;
  if (exponent === 31) return fraction ? NaN : sign * Infinity;
  return sign * (1 + fraction / 1024) * 2 ** (exponent - 15);
}

export class Engine {
  readonly kind: Kind;
  readonly header: Header;
  readonly hop: number;
  readonly sampleRate = SAMPLE_RATE;
  readonly #wasm: Exports;

  constructor(wasm: Exports, header: Header) {
    this.#wasm = wasm;
    this.header = header;
    this.kind = header.kind;
    this.hop = wasm.hop();
  }

  /** The bytes of WebAssembly memory in use (it grows to the longest input, then stays). */
  get memoryBytes(): number {
    return this.#wasm.memory.buffer.byteLength;
  }

  #begin(ids: ArrayLike<number>, options: SpeakOptions): number {
    const w = this.#wasm;
    const count = ids.length;
    if (count < 1) throw new Error("no tokens");
    const { vocab, voices } = this.header.config;
    const voice = options.voice ?? (this.kind === "tiny-voca" ? 1 : 0);
    if (!(voice >= 0 && voice < voices)) throw new Error(`no voice ${voice}`);
    const at = w.begin(count);
    const inputs = new Int32Array(w.memory.buffer, at, 3 * count);
    for (let i = 0; i < count; i++) {
      const id = ids[i];
      if (!(id >= 0 && id < vocab)) throw new Error(`token id ${id} is out of range`);
      inputs[i] = id;
      const stress = options.stress?.[i] ?? 0;
      if (this.kind === "tiny-voca" && !(stress >= 0 && stress <= 2)) throw new Error(`stress ${stress} is out of range`);
      inputs[count + i] = stress;
      inputs[2 * count + i] = options.durations?.[i] ?? 0;
    }
    if (this.kind === "tiny-voca" && !options.stress) throw new Error("tiny-voca needs the stress of each token");
    if (options.durations && options.durations.length !== count) throw new Error("one duration for each token");
    const speed = options.speed ?? 1;
    if (!(speed >= 0.25 && speed <= 4)) throw new Error("speed must be between 0.25 and 4");
    const frames = w.durations(voice, speed, options.durations ? 1 : 0);
    if (frames < 1) throw new Error("the utterance has no frames");
    return frames;
  }

  /** The frames of each token, without the audio. */
  durations(ids: ArrayLike<number>, options: SpeakOptions = {}): Int32Array {
    this.#begin(ids, options);
    return new Int32Array(this.#wasm.memory.buffer, this.#wasm.durationsPointer(), ids.length).slice();
  }

  speak(ids: ArrayLike<number>, options: SpeakOptions = {}): Speech {
    const w = this.#wasm;
    const frames = this.#begin(ids, options);
    const durations = new Int32Array(w.memory.buffer, w.durationsPointer(), ids.length).slice();
    let noiseGiven = 0;
    if (this.kind === "tiny-voca" && options.noise) {
      const noise = options.noise(frames);
      if (noise.length !== frames * this.hop) throw new Error(`the noise needs ${frames * this.hop} samples`);
      const at = w.noise();     // may grow the memory: read the buffer after it
      new Float32Array(w.memory.buffer, at, noise.length).set(noise);
      noiseGiven = 1;
    }
    const voice = options.voice ?? (this.kind === "tiny-voca" ? 1 : 0);
    const at = w.audio(voice, options.pitchShift ?? 0, options.pitchRange ?? 1, noiseGiven, options.seed ?? 0);
    const audio = new Float32Array(w.memory.buffer, at, frames * this.hop).slice();
    return { audio, durations };
  }
}

/** Makes an engine from the WebAssembly file (bytes or a compiled module) and a weight file. */
export async function createEngine(wasm: BufferSource | WebAssembly.Module, weights: ArrayBuffer): Promise<Engine> {
  const { header, data } = readHeader(weights);
  const module = wasm instanceof WebAssembly.Module ? wasm : await WebAssembly.compile(wasm);
  const instance = await WebAssembly.instantiate(module, { env: { abort: () => { throw new Error("engine abort"); } } });
  const w = instance.exports as unknown as Exports;
  // The tensors, as float32, each at a 16-byte boundary.
  const sizes = header.tensors.map(([, shape]) => shape.reduce((a, b) => a * b, 1));
  const padded = sizes.map((n) => Math.ceil(n / 4) * 4);
  const base = w.alloc(padded.reduce((a, b) => a + b, 0) * 4);
  const table = w.alloc(sizes.length * 4);
  const pointers = new Uint32Array(w.memory.buffer, table, sizes.length);
  const memory = new Float32Array(w.memory.buffer);
  const bytesPer = header.dtype === "f16" ? 2 : 4;
  let source = data;
  let target = base;
  for (let i = 0; i < sizes.length; i++) {
    pointers[i] = target;
    if (header.dtype === "f32") {
      memory.set(new Float32Array(weights, source, sizes[i]), target / 4);
    } else {
      const bits = new Uint16Array(weights, source, sizes[i]);
      for (let j = 0; j < sizes[i]; j++) memory[target / 4 + j] = half(bits[j]);
    }
    source += Math.ceil((sizes[i] * bytesPer) / 16) * 16;
    target += padded[i] * 4;
  }
  if (source !== weights.byteLength) throw new Error("the weight file has the wrong size");
  w.bind(header.kind === "tiny-voca" ? 0 : 1, table, header.config.head_blocks ?? 0);
  return new Engine(w, header);
}
