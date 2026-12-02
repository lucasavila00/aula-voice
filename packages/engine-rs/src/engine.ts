// The JavaScript side of the Rust engine's WebAssembly build. It has the API of @aula-voice/engine, so
// either engine can be used:
//
//   const engine = await createEngine(wasmBytes, weightBytes);
//   const { audio, durations } = engine.speak(ids, { stress, voice: 1 });
//
// Everything runs on the calling thread. The same inputs give the same audio on every run.
// The Rust code checks the weight file and the inputs; this file checks only what the C ABI cannot
// carry (numbers that are not integers).

export type Kind = "tiny-voca" | "student";

export const SAMPLE_RATE = 24000;

export interface SpeakOptions {
  /** tiny-voca: the stress of each token (0, 1 or 2). */
  stress?: ArrayLike<number>;
  /** The voice (default: 1 for tiny-voca, M2; 0 for the student). */
  voice?: number;
  /** 1 is as predicted; larger is faster. From 0.25 to 4. */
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

/** The encoder output [tokens, 192] and the duration logits [tokens, outputs]. */
export interface Encoding {
  encoder: Float32Array;
  logits: Float32Array;
}

interface Exports {
  memory: WebAssembly.Memory;
  input(bytes: number): number;
  load(): number;
  kind(): number;
  hop(): number;
  parity(): number;
  args(tokens: number, noise: number): number;
  speak(tokens: number, flags: number, voice: number, speed: number, pitchShift: number, pitchRange: number, seed: number): number;
  durations(tokens: number, flags: number, voice: number, speed: number): number;
  encode(tokens: number, flags: number, voice: number): number;
  output(): number;
  output_length(): number;
  error(): number;
  error_length(): number;
}

const STRESS = 1, DURATIONS = 2, NOISE = 4, VOICE = 8;

function integers(name: string, values: ArrayLike<number>, max: number): void {
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (!Number.isInteger(v) || v < 0 || v > max) throw new Error(`${name} ${String(v)} (at ${i}) is out of range: it must be a whole number from 0 to ${max}`);
  }
}

export class Engine {
  readonly kind: Kind;
  readonly hop: number;
  readonly sampleRate = SAMPLE_RATE;
  /** True for the parity build (the student's inverse DFT as a matrix product). */
  readonly parity: boolean;
  readonly #w: Exports;

  constructor(w: Exports) {
    this.#w = w;
    this.kind = w.kind() === 0 ? "tiny-voca" : "student";
    this.hop = w.hop();
    this.parity = w.parity() === 1;
  }

  /** The bytes of WebAssembly memory (it grows to the longest input, then stays). */
  get memoryBytes(): number {
    return this.#w.memory.buffer.byteLength;
  }

  #fail(): never {
    const w = this.#w;
    throw new Error(new TextDecoder().decode(new Uint8Array(w.memory.buffer, w.error(), w.error_length())));
  }

  /** Writes the arguments; returns the flags. */
  #args(ids: ArrayLike<number>, options: SpeakOptions, noise?: Float32Array): number {
    const w = this.#w;
    const count = ids.length;
    integers("token id", ids, 0x7fffffff);
    if (options.stress) integers("stress", options.stress, 255);
    if (options.durations) integers("duration", options.durations, 0x7fffffff);
    if (options.voice !== undefined) integers("voice", [options.voice], 0x7fffffff);
    if (options.seed !== undefined) integers("seed", [options.seed], 0xffffffff);
    if (options.stress && options.stress.length !== count) throw new Error(`${options.stress.length} stress values for ${count} tokens`);
    if (options.durations && options.durations.length !== count) throw new Error(`${options.durations.length} durations for ${count} tokens`);
    const at = w.args(count, noise?.length ?? 0);
    const view = new Uint32Array(w.memory.buffer, at, 3 * count + (noise?.length ?? 0));
    for (let i = 0; i < count; i++) {
      view[i] = ids[i];
      view[count + i] = options.stress?.[i] ?? 0;
      view[2 * count + i] = options.durations?.[i] ?? 0;
    }
    if (noise) new Float32Array(view.buffer, at + 12 * count, noise.length).set(noise);
    return (options.stress ? STRESS : 0) | (options.durations ? DURATIONS : 0) | (noise ? NOISE : 0)
      | (options.voice !== undefined ? VOICE : 0);
  }

  #output(): Uint32Array {
    const w = this.#w;
    return new Uint32Array(w.memory.buffer, w.output(), w.output_length());
  }

  /** The frames of each token, without the audio. */
  durations(ids: ArrayLike<number>, options: SpeakOptions = {}): Int32Array {
    const flags = this.#args(ids, options);
    if (this.#w.durations(ids.length, flags, options.voice ?? 0, options.speed ?? 1) !== 0) this.#fail();
    return new Int32Array(this.#output().slice().buffer);
  }

  /** The audio and the frames of each token. */
  speak(ids: ArrayLike<number>, options: SpeakOptions = {}): Speech {
    let noise: Float32Array | undefined;
    if (this.kind === "tiny-voca" && options.noise) {
      const frames = this.durations(ids, options).reduce((a, b) => a + b, 0);
      noise = options.noise(frames);
    }
    const flags = this.#args(ids, options, noise);
    const w = this.#w;
    const status = w.speak(ids.length, flags, options.voice ?? 0, options.speed ?? 1, options.pitchShift ?? 0,
      options.pitchRange ?? 1, options.seed ?? 0);
    if (status !== 0) this.#fail();
    const out = this.#output();
    return {
      durations: new Int32Array(out.slice(0, ids.length).buffer),
      audio: new Float32Array(out.slice(ids.length).buffer),
    };
  }

  /** The encoder output and the duration logits (for tests that compare stages). */
  encode(ids: ArrayLike<number>, options: SpeakOptions = {}): Encoding {
    const flags = this.#args(ids, options);
    if (this.#w.encode(ids.length, flags, options.voice ?? 0) !== 0) this.#fail();
    const out = new Float32Array(this.#output().slice().buffer);
    return { encoder: out.slice(0, ids.length * 192), logits: out.slice(ids.length * 192) };
  }
}

/** Makes an engine from the WebAssembly file (bytes or a compiled module) and a weight file. */
export async function createEngine(wasm: BufferSource | WebAssembly.Module, weights: ArrayBuffer | ArrayBufferView): Promise<Engine> {
  const module = wasm instanceof WebAssembly.Module ? wasm : await WebAssembly.compile(wasm);
  const instance = await WebAssembly.instantiate(module, {});
  const w = instance.exports as unknown as Exports;
  const bytes = ArrayBuffer.isView(weights) ? new Uint8Array(weights.buffer, weights.byteOffset, weights.byteLength) : new Uint8Array(weights);
  const at = w.input(bytes.length);
  new Uint8Array(w.memory.buffer, at, bytes.length).set(bytes);
  if (w.load() !== 0) {
    throw new Error(new TextDecoder().decode(new Uint8Array(w.memory.buffer, w.error(), w.error_length())));
  }
  return new Engine(w);
}
