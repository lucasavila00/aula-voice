# Run 6 (arm 23): the network and its training

This is the current narrator of aula-voice: release [v0.2.0](https://github.com/lucasavila00/aula-voice/releases/tag/v0.2.0) and the scale run to 200k steps. The reasons for this design are in [ADR-001](../adr/001-run-6-narrator-head.md).

## Inputs and outputs

| | Shape | Meaning |
| --- | --- | --- |
| `input_ids` | int64 [1, N] | Kokoro token ids (eSpeak NG `en-gb` phonemes), with the pad id at both ends |
| `voice` | int64 [1] | the voice index (one voice: `bf_emma`) |
| `speed` | float32 [1] | 1.0 = the predicted durations |
| `audio` | float32 [1, samples] | mono audio at 24 kHz |
| `durations` | int64 [1, N] | frames of 300 samples (12.5 ms) for each token |

The output is the same on every run: no noise input, no sampling.

## The network (8,982,287 parameters)

The body is tiny-voca's acoustic model (Apache-2.0, see `NOTICE`), with Kokoro's tokens.

| Part | Parameters | Shape |
| --- | ---: | --- |
| `tokens`, `voices` | 34,368 | embeddings of 192 channels (178 tokens, 1 voice) |
| `encoder` | 1,588,864 | 4 transformer layers, 192 channels, 4 heads, feedforward 640, kernel 7 |
| `duration` | 123,777 | 2 convolutions of 128 channels, then one output for each token |
| `frame_position`, `frame_voices` | 960 | the frame inputs after the length regulator |
| `prosody_stack` | 794,624 | frame transformer A: 2 layers |
| `prosody_head`, `prosody_projection` | 1,347 | log F0 (ref. 200 Hz), voicing and energy for each frame |
| `acoustic_stack` | 1,985,984 | frame transformer B: 5 layers |
| `head.*` | 4,452,363 | the `convnext-src` head (below) |

### The head: `convnext-src`

1. **The source.** A sum of harmonics at the predicted F0 (clamped to 50–600 Hz). Each harmonic k has a fixed start phase, 2π·hash32(20261203 + k)/2³². The harmonics go up to 5 kHz only (`harmonic_limit` 0.2083 × 24 kHz). The phase of F0 is summed in float64.
2. **The source STFT.** Window 1,200, hop 300, 601 bins, frame for frame with the output. Bins above 5,040 Hz get no source. For each bin: the scaled log magnitude, and the cosine and sine of the phase (3 × 601 values).
3. **The trunk.** The input layer (`head.embed`, kernel 7) takes body B's output and the pitch, voicing and energy (195 → 256 channels). `head.source_in` (1,803 → 256) adds the source features. Then 8 ConvNeXt blocks (256 channels, inner 768, kernel 7), a layer norm and `head.out` (256 → 1,803).
4. **The output spectrum.** For each bin: exp(log magnitude) × e^(i·phase correction) × the source phasor, plus exp(aperiodic log magnitude) × a fixed phase table. The table is 2π·hash32 of the frame (mod 256) and the bin. Both magnitudes are clipped at exp(6).
5. **The inverse STFT** (window 1,200, hop 300) gives the audio.

So the phase of each harmonic follows F0, and the head learns only a smooth correction. Above 5 kHz, and in the aperiodic part, the head makes its own sound.

## Training

| Setting | Value |
| --- | --- |
| Code | `scripts/run6.sh` on main |
| Data | `full-012-kokoro-f0-phonevoice-durfix`: Kokoro `bf_emma` audio of about 25 h of text; the durations are on each token's own sound |
| Labels | `--pitch-labels kokoro`: F0 from Kokoro's own curve, voicing from the phonemes |
| Head flags | `--head convnext-src --source-phase seeded --source-aperiodic --harmonic-limit 0.2083` |
| Loss weights | duration 1, pitch 2, pitch spread 2, voicing 1, energy 1, mel head 2, STFT 2, mel 10, phase 2.0 (`--phase-loss 2.0`: instantaneous frequency and group delay) |
| GAN | `--gan-ratio 0.7`, from step 8,000 with a ramp of 3,000 steps, feature matching 30, 2 crops of 8,192 samples |
| Teacher forcing | held for 3,000 steps, then ramped off over 7,000 steps |
| Optimizer | AdamW, betas (0.8, 0.99), learning rate 3e-4, warmup 1,000 steps, half-life 100,000 steps, gradient clip 10 |
| Batch | at most 12,800 frames and 16 utterances |
| Precision | bf16 on an RTX 4090 |
| Seed | 20261201 |
| Milestones | every 2,000 steps to 20k, then every 10,000 steps |

## Training metrics so far

The scores are on the 9 probes and the validation clips, at each milestone. Lower is better for mel, STFT and CPP. Kokoro is the target.

| Step | Mel | STFT | CPP | CPP probe 5 | Shimmer | 4–8 kHz periodicity | HF pulse | RPD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8k | 0.2275 | 0.7538 | 1.093 | 1.098 | 0.162 | 0.238 | 2.98 | 0.185 |
| 12k | 0.2654 | 0.7885 | 1.016 | 1.008 | 0.175 | 0.274 | 3.53 | 0.181 |
| 16k | 0.2627 | 0.7758 | 1.078 | 1.068 | 0.162 | 0.284 | 3.58 | 0.246 |
| 20k | 0.2616 | 0.7721 | 1.021 | 1.038 | 0.162 | 0.280 | 3.56 | 0.181 |
| 30k | 0.2464 | 0.7352 | 1.079 | 0.999 | 0.159 | 0.288 | 3.55 | 0.195 |
| 50k (v0.2.0) | 0.2350 | 0.7070 | 1.089 | 1.120 | 0.165 | 0.290 | 3.62 | 0.193 |
| 70k | 0.2270 | 0.6928 | 1.073 | 1.030 | 0.167 | 0.285 | 3.62 | 0.168 |
| Kokoro | – | – | 1.049 | – | 0.156 | 0.299 | 3.71 | 0.182 |

- The GAN starts at 8k, so mel and STFT rise at 12k and then fall again.
- CPP (cepstral peak prominence) is the measure that follows the "twang". Above Kokoro's 1.049 is more twang.
- The run goes to 200k. This table will get the later steps.

## Weight files (v0.2.0)

| File | Bytes | Contents |
| --- | ---: | --- |
| `model.safetensors` | 35,955,076 | all f32 |
| `model.f16.safetensors` | 17,990,326 | all f16 |
| `model.f16-text-fp32.safetensors` | 21,484,448 | f16; tokens, voices, encoder and duration in f32 (**aula uses this file**) |
| `model.f16-text-prosody-fp32.safetensors` | 23,076,822 | as above, and the prosody parts in f32 |

The three f16 files give the same durations as f32. The math is in f32 in every case.
