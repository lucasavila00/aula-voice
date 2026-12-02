// The weight file format of the engines ("AVW1", written by aula_voice.engine_weights), for the tests:
// the names of the tensors and the header. It does not depend on an engine.

export type Kind = "tiny-voca" | "student";

/** The header of a weight file. */
export interface Header {
  kind: Kind;
  dtype: "f32" | "f16";
  config: { vocab: number; voices: number; channels: number; head_blocks?: number };
  tensors: [string, number[]][];
}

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

/** Reads the header of a weight file; `data` is the byte offset of the first tensor. */
export function readHeader(file: ArrayBuffer): { header: Header; data: number } {
  const bytes = new Uint8Array(file);
  if (new TextDecoder().decode(bytes.subarray(0, 4)) !== "AVW1") throw new Error("not an engine weight file");
  const length = new DataView(file).getUint32(4, true);
  const header = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + length))) as Header;
  return { header, data: Math.ceil((8 + length) / 16) * 16 };
}
