# Notes: the head (convnext-src)

The sources of the video "The Head". Each paragraph names the files below in `sources`. Paths start in `video/`, where `aula check` runs. The source of truth is the current code (`../src/aula_voice/model.py`), the exported student config, and `../docs/model.md` where it describes the current design. Research history stays in the docs and is not spoken here.

## Rates and sizes (exported `student_config`)

| Quantity | Value | Where |
| --- | --- | --- |
| Sample rate | **24,000** Hz | `Config.sample_rate` |
| Hop | **300** samples = **12.5** ms | `Config.hop` |
| Frames per second | **80** | sample_rate / hop |
| Inverse-STFT window | **600** samples = **25** ms (Hann) | `Config.istft_fft` (= `head_fft` **600**; `n_fft` 1,200 is for the labels and the mel targets only); `hann` |
| Frequency bins | **301** (= 600/2 + 1), **40 Hz** apart (0–12 kHz) | `sample_rate / istft_fft` |
| Hop / overlap | **300** samples; overlap **300** (50%): each sample is in two windows | hop; overlap-add in `istft_crop` |
| Body channels | **192** | `Config.channels` |
| Condition channels | **3** (pitch, voicing, energy) | `hard_prosody` / `decode` |
| Head channels | **256** | `Config.head_channels` |
| ConvNeXt blocks | **8** (inner **768**, kernel **7**) | `Config.head_blocks` |
| Harmonic band limit | **0.1042** × 24 kHz = **2,500.8** Hz | `Config.harmonic_limit` |
| Soft edge | **1** octave: the harmonics fade to 0 at **5,001.6** Hz | `Config.source_fade` |
| Pitch clamp | **50–600** Hz | `Config.f0_min` / `f0_max` |
| Source phase | seeded (`hash32`) | `Config.source_phase` |
| Aperiodic part | on; noise in time (`aperiodic_noise` "time") | `Config.source_aperiodic`, `Config.aperiodic_noise` |

Frame t of the output covers samples `[t·300, (t+1)·300)` of the wave (`model.py` docstring).

## Inputs to the head (`Student.decode` → `head(hidden, condition, mask)`)

**"Body" in this video** means two related things, introduced in order:

1. **The body of the model** — everything before the head: token embeddings, text encoder, duration predictor, expand, frame transformer A (prosody), frame transformer B (`acoustic_stack`). Not the head.
2. **The body input to the head** — the per-frame vector `hidden` `[T, 192]` that B writes. It is **not** the raw token embedding. Tokens were expanded to a frame timeline; A predicted the curves; B mixes the expanded timeline with `prosody_projection(condition)` and outputs 192 numbers per frame (`Student.decode`).

Per utterance of T frames into `head(...)`:

1. **`hidden`** `[T, 192]` — body input (frame transformer B / `acoustic_stack` output).
2. **`condition`** `[T, 3]` — pitch (log F0 / 200 Hz), voicing (0 or 1), energy (normalised log RMS). F0 = fundamental frequency.

The source inside the head reads **only** `condition[..., 0]` (pitch). Voicing and energy still enter the trunk through `embed` (concatenated with `hidden`).

## One frame through the machine (`ConvNeXtSourceHead`)

1. **Pitch → F0.** `frequency(log_f0)` → Hz in 50–600.
2. **Harmonic source.** `harmonic_train`: sum of harmonics 1…H at F0, each with fixed start phase `SEEDED_PHASES[k]`. H ≈ 2,500 / F0 harmonics at full level (about **12** at 200 Hz, about **50** at 50 Hz); the harmonics up to ≈ 5,000 / F0 are in the soft edge (about **12** more at 200 Hz). Output is a continuous wave at 24 kHz; for the STFT of frame t the window is **600** samples, samples `[t·300 − 150, t·300 + 450)`.
   **Soft edge.** The release has `harmonic_limit` 0.1042 (0.1042 × 24,000 = 2,500.8 Hz) and `source_fade` 1 octave. Harmonic k has level 1 up to 2.5 kHz, then `0.5 + 0.5 cos(pi x)` with x = log2(f / 2,500.8 Hz) clamped to [0, 1], so it reaches 0 at 2,500.8 × 2 = 5,001.6 Hz (a raised cosine on an octave scale; level 0.5 at ≈ 3,537 Hz). `fade_level` and `harmonic_train` in `model.py`. The head sees the source up to 5 kHz. The output phase is the source's only below 2.5 kHz; above it the trunk sets the phase (`source_band`, `ConvNeXtSourceHead.features`).
3. **Source STFT.** `rfft` → **301** complex bins, 40 Hz apart. Bins above 5,001.6 Hz plus the main lobe of the window (two bins, 80 Hz) are treated as empty (no source): `source_band(c, c.source_fade)`.
4. **Source features.** Per bin: scaled log magnitude, cos(phase), sin(phase) → **903** = 3 × 301. Linear `source_in`: 903 → 256.
5. **Body path.** `cat(hidden, condition)` → **195** → `embed` Conv1d → **256**. Add `source_in` features.
6. **Trunk.** 8 ConvNeXt blocks at 256 channels → `out` → **903** = 3 × 301 with `source_aperiodic`: **log magnitude** (full harmonic level per bin — not a gain on the source magnitude), **phase correction** (added to the source phase), **aperiodic log magnitude**.
7. **Spectrum** (`ConvNeXtSourceHead.spectrum`): harmonic = `polar(exp(log_mag), phase_Δ) * source_phasor`; aperiodic = `exp(aperiodic) * noise_rows(T)[t]`, row t of the STFT of the noise in time (below); **sum**. Magnitudes clipped at exp(6). Source features tell the trunk where F0 lines sit; the source phasor is the source's only up to 2.5 kHz (plus two bins) and 1 above it; above ≈5 kHz the source is empty.
   **The noise in time** (`aperiodic_noise` "time"; `time_noise`, `time_noise_spectrum`). Sample n of the noise is hash32(`NOISE_SEED` + n), scaled to zero mean and unit variance: a function of the sample index only, with no repeat for 2³² samples (about 49 hours). Its STFT has the frames and the 600-sample Hann window of the source STFT, divided by the square root of the sum of the squared window, so each bin has a mean power of 1. The trunk's aperiodic magnitude scales each bin of it. No random seed: the same tokens give the same wave.
8. **Inverse STFT.** `irfft` → 600 samples per frame; Hann window; overlap-add with hop 300; crop → **300** new samples for that frame (12.5 ms).

## Why each stage (mechanism, not history)

- **Bin grid, not samples:** pitch and breath are structure in frequency (lines at k·F0, floor between); editing 301 bins is easier than writing 300 samples.
- **Harmonic source:** voiced speech is nearly periodic; locking phase to F0 keeps harmonics coherent across frames.
- **Predicted magnitude + phase correction (not a raw waveform):** the trunk writes levels on the grid; ISTFT already turns bins into samples; phase correction is a smooth nudge on the source phase.
- **Aperiodic noise in time:** breath and noise between harmonics need a noise whose level the trunk sets. The noise is a fixed function of the sample index, with no random seed (same tokens → same wave).
- **ISTFT hop 300:** one frame in → 300 samples out; overlap-add makes the wave continuous and fast to compute.

## Left to the docs on purpose

Arms, rejected heads, release identity, export SNR tables, ONNX opset lists: ADR-001 / arch / `docs/model.md`.
