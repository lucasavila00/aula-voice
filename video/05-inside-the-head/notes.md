# Notes: inside the head (real values of v0.2.12)

The sources of the video "Inside the Head". Each paragraph names the files below in `sources`. Paths start in `video/`, where `aula check` runs. The source of truth is the current code (`../src/aula_voice/model.py`, `../src/aula_voice/config.py`) and the values that `../src/aula_voice/head_inside.py` writes to `05-inside-the-head/head.json` from the release v0.2.12 (run 7 arm 38 at step 50,000). Research history is not spoken here.

Make the data again with:

    uv run --frozen python -m aula_voice.head_inside --json video/05-inside-the-head/head.json --samples video/05-inside-the-head/samples

## The sentence and the frame

- Sentence: "At about eight steps a second." Voice `bf_emma`.
- A frame is 300 samples at 24,000 Hz: 12.5 ms (80 frames a second).
- The video follows **frame 66**, the middle of the vowel of "eight" (token `A`, frames 63 to 69). Its F0 is **203.27 Hz**, voiced.
- Other frames: the /s/ of "steps" at frame **82** (not voiced), the /t/ of "steps" at frames **84 to 87** (its burst peaks at frame 86), and the first voiced frame after it at frame **88**.
- The clips and the strip keep frames 17 to 159 (the pads cut to 4 frames before and 8 frames after).

## Settings (the release's `student_config`, `head.json` `settings`)

| Quantity | Value | Where |
| --- | --- | --- |
| Body values per frame | **192** | `channels` |
| Condition values per frame | **3**: pitch, voicing, energy | `Student.decode`, `hard_prosody` |
| Head channels | **256** | `head_channels` |
| Input layer | Conv1d 195 → 256, kernel **7** (3 frames on each side) | `Head.embed` |
| Blocks | **8** ConvNeXt blocks, kernel **7**, inner **768** | `head_blocks`, `head_kernel`, `head_inner` |
| Inverse STFT window | **600** samples = **25 ms** (periodic Hann) | `head_fft`, `Config.istft_fft`, `hann` |
| Bins | **301** (= 600 / 2 + 1), **40 Hz** apart, 0 to 12 kHz | `Head.bins` |
| Hop | **300** samples; each output sample is the sum of **2** frames | `hop`, `overlap_add` |
| Harmonic band limit | 0.1042 × 24,000 = **2,500.8 Hz** | `harmonic_limit` |
| Soft edge | **1** octave: the harmonics fade (raised cosine) from 2,500.8 Hz to **5,001.6 Hz** | `source_fade`, `fade_level` |
| Input band | the source features are empty from bin **128** (5,120 Hz) up: above 5,001.6 Hz + 2 bins | `source_band(c, source_fade)` |
| Output band | the source phasor is 1 from bin **65** (2,600 Hz) up: above 2,500.8 Hz + 2 bins. There the trunk makes the phase | `source_band(c)`, `source_features` |
| Magnitude cap | exp(6) for both parts | `spectrum` |
| Aperiodic noise | `"time"`: sample n = ((hash32(NOISE_SEED + n) + 0.5) / 2^32 − 0.5) × √12 | `time_noise` |

## The steps of the head (`ConvNeXtSourceHead.spectrum`, `Head.trunk`, `Head.forward`)

1. **Input.** `cat(hidden, condition)` → 195 values a frame → `embed` (Conv1d, kernel 7) → 256. Each output frame mixes 7 input frames.
2. **Source.** `harmonic_train`: harmonics of F0 with fixed start phases, level 1 up to 2,500.8 Hz, then a raised cosine to 0 at 5,001.6 Hz. For frame 66 (F0 203.27 Hz): harmonics at about 203, 407, 610 Hz and so on; the peaks of the source STFT are every **5 bins** (bins 5, 10, 15, …).
3. **Source STFT.** `source_spectrum`: the 600-sample window of the frame (samples 66 × 300 − 150 to 66 × 300 + 450), periodic Hann, `rfft` → 301 bins.
4. **Source features.** `source_features`: for each bin, (log(magnitude + 1e-4) + 4) / 5, the cosine and the sine of its phase → 903 values → `source_in` (Linear 903 → 256), added to the input layer's output, then `norm_in` (layer norm).
5. **One ConvNeXt block** (`ConvNeXtBlock.forward`): depthwise Conv1d (each channel alone, 7 frames) → layer norm → Linear 256 → 768 → GELU → Linear 768 → 256 → times `gamma` (one scale per channel) → added to the block's input.
   - Frame 66 in block 1: the input has a length (norm) of **7.32**; the change that the block adds has a length of **1.36**; the ratio is **0.19**.
   - After the GELU, **17 %** of the 768 values are above 0.01.
   - Mean |gamma| of block 1: **0.064**. Of blocks 1 to 8: 0.064, 0.071, 0.114, 0.158, 0.213, 0.287, 0.350, 0.418.
   - |change| / |input| of frame 66 in blocks 1 to 8: **0.19, 0.18, 0.32, 0.40, 0.25, 0.35, 0.37, 0.37**.
6. **Receptive field.** 9 convolutions of kernel 7 (the input layer and 8 blocks) → **27 frames** on each side = **337.5 ms**. The gradient of frame 66's output reaches input frames **39 to 93**, and is zero outside (`head_inside.reach`). Its largest values (above a tenth of its peak) are on frames **57 to 72**.
7. **Output layer.** `norm_out` (layer norm), then `out` (Linear 256 → 903 = 3 × 301): for each bin a log magnitude, a phase, and an aperiodic log magnitude.
8. **Harmonic part.** `polar(exp(min(log magnitude, 6)), phase) × source phasor`: the angles add, and the length is the magnitude.
   - Bin **15** (600 Hz), the 3rd harmonic of frame 66: source angle **0.87** rad, trunk angle **−1.58** rad, output angle **−0.71** rad, magnitude **1.92**.
   - Frame 67, same bin: source angle **−2.59**, trunk angle **−1.84**, output angle **1.85**, magnitude **2.42**. The trunk angle moved by **0.26** rad.
   - The source phase of the 3rd harmonic turns by 2π × 3 × F0 × 300 / 24,000 in one hop: **47.9 rad** (about **7.6 turns**) at the F0 of frame 66 (203.27 Hz), and about **7.4 turns** at the F0 of frame 67 (198.56 Hz). Between the two frames it turns **about seven and a half times**. The two angles (0.87 and −2.59 rad) fit 7 whole turns plus 0.45 of a turn (7.45 turns).
   - Bin **80** (3,200 Hz), above bin 65: source phasor angle **0**; trunk angle **1.65** (frame 66) and **1.53** (frame 67), magnitude **0.58** (frame 66) and **2.16** (frame 67): the trunk sets the phase alone.
9. **Aperiodic part.** `exp(min(aperiodic, 6)) × noise row t`. The noise row is the STFT of the noise in time with the window of the frame, divided by √(Σ w²), so each bin has a mean power of 1 (`time_noise_spectrum`).
   - Frame 66: the mean magnitude over the bins is **0.006** for the aperiodic part and **0.94** for the harmonic part. The largest aperiodic magnitude is **0.31** (bin 94, 3,760 Hz).
   - Over the sentence, the aperiodic part of the wave peaks at **0.022** (frame 61); the whole wave peaks at **0.73** (frame 40), and at **0.48** in the vowel of "eight".
   - The /s/ of "steps" (frame 82): the harmonic part has a mean magnitude of about **5.5 to 6.0** in the bins 6 to 10 kHz (bins 150 to 249), above the output band edge, where the trunk sets the phase. The aperiodic part there has a mean magnitude below **0.004** (its largest bin is **0.083**, bin 177).
10. **Inverse STFT** (`Head.forward`, `istft_crop`): `irfft` of the 301 bins → **600** samples; times the Hann window; overlap-add with hop 300; divide by the sum of the squared windows; drop 150 samples at each end. The sum of the squared windows over the 300 samples of a frame goes from **0.5** to **1.0**. Output samples 19,800 to 20,099 are frame 66.

## The window size (`Config.head_fft` comment in `config.py`)

- A window of 600 samples spans 25 ms. A window of 1,200 samples spans 50 ms. The config says: "a smaller size (600) gives finer time, so a stop and the next vowel do not share one 50 ms window".
- In this sentence: the window of frame 86 (the burst of /t/) covers samples 25,650 to 26,249 (frames 85.5 to 87.5). The vowel starts at frame 88 (sample 26,400). A 1,200-sample window centred on frame 87 would cover frames 85.5 to 89.5: the burst and the vowel.

## The clips (`samples/`, `manifest.json`)

- `head-whole.wav`: the head's wave, frames 17 to 159 (1.78 s).
- `head-harmonic.wav`: only the harmonic part, through the same inverse STFT.
- `head-aperiodic.wav`: only the aperiodic part. The two parts add up to the whole (the inverse STFT is linear).
