# ADR-001: Run 6 uses the convnext-src head (arm 23)

**Date:** 2026-12-05
**Status:** Accepted. The code is in main (PR #102). Release v0.2.0 is arm 23 at step 50,000.
**Period of the research:** 2026-12-03 to 2026-12-05.

## Context

aula's narrator is a student of Kokoro. Runs 1 to 5 used a head of 8 ConvNeXt blocks, then
magnitude and phase for each bin, then an inverse STFT (window 1,200, hop 300, 24 kHz).

On 2026-12-03 the owner compared probe 0 ("It runs at twenty-four kilohertz…") with Kokoro.
Kokoro sounds like a person. The student does not. The first word, "It runs", has a smear in the
high harmonics (#78).

On probe 0, from 0.111 s to 0.4 s:

| | Kokoro | Run 1 at 100k | Run 5 at 100k |
| --- | --- | --- | --- |
| Harmonic lines | clean up to 5–7 kHz | broken above about 2.5 kHz | thin and irregular above 3 kHz |
| Energy above 4 kHz | −19 dB | −12 dB | −21 dB |

Why the ConvNeXt head could not fix it:

- The head must make the phase of each bin in each frame. A harmonic must move its phase by
  2π × f × 300 / 24,000 from frame to frame. An error of 10 Hz is about 1/8 of a cycle, and the
  overlap-add then smears the harmonic.
- No loss sees this phase. The mel loss, the STFT magnitudes and the discriminators see only
  magnitudes or short waveforms. Above about 2 kHz, one mel band holds many harmonics.
- More steps do not help: run 5 from 10k to 100k did not change the 4–8 kHz band.
- The 4–8 kHz band periodicity of runs 1 and 5 (about 0.273) was below random phase (0.277).
  Kokoro is 0.299.

The owner made this a gate: no release and no full run until the harmonics are fixed in a smoke run.
The plan was #84.

The rules of the model stay: the same output on every run (no noise input, no sampling), a
duration for each token, and a size and speed that fit aula's engine.

## How the research went

The steps are in order. "The ear" is the owner's verdict on the listening page.

### 1. The harmonic head (#78, #85; 2026-12-03)

**Tried:** a band-limited pulse train at F0 as a source. The trunk gives a real gain for each bin
and an aperiodic part. Spectrum = gain × STFT(source) + aperiodic part.

- **First smoke run** (RTX 2070, 10k steps, about 48 min, $0): fail. The head did not use the
  source. Only 0–24% of the voiced power came from it. 4–8 kHz periodicity 0.251.
- **The voiced limit** (`--aperiodic-cap 0.5`, PR #83): the aperiodic part may be at most 0.5 of
  the source in each voiced bin. Before the GAN (8k) it passed: source share 83–91%, mel 14%
  better than run 5. After the GAN (10k) it failed: mel +34%, and the source share at
  0–1 kHz fell to 52%.
- **Run A** (seeded start phases, GAN ratio 0.7): fail, mel +30%. My first cause (the sharp peak
  of the in-phase pulse) was wrong. Without the peak, the GAN still broke the head.
- **Run B** (in-phase pulse, GAN ratio 0.2): mel −0.1%, STFT +2.4%. It passed the numbers.

**The ear on run B at 10k:** "it did fix the harmonics but it sounds like the head of the
tiny-voca with a certain roughness to it". At 20k and later the owner found it flat. Kept as the
base for the next step.

### 2. The source phase arms (#88, #90, PRs #89, #94, #95; 2026-12-04)

The roughness came from the source. A CPU analysis of run B showed it: median shimmer 0.203 dB
(Kokoro 0.156), and a crest factor of 13.0 dB (Kokoro 9.6). The aperiodic part and the gain
did not cause it. So each arm changed only the phase of the source harmonics.

| Arm | What it is | Numbers | The ear | Result |
| --- | --- | --- | --- | --- |
| in phase | all harmonics start at 0 | crest 13–14 dB | rough | dropped |
| seeded | harmonic k starts at a fixed hashed phase | shimmer 0.156–0.159, HF pulse 2.90 | "an old phone, dull… but consistent… not in uncanny valley"; later "a metallic hiss" | best harmonic head; dropped later |
| seeded, no GAN | seeded, GAN off | mel and STFT the best of all | "the gan is needed" | dropped |
| Schroeder, learned all-pass, hybrid | other fixed or learned phases | (PR #89) | not better | dropped |
| minimum phase | phase from the gain envelope, as in WORLD | RPD 0.151 (Kokoro 0.182), HF pulse 4.17 | "a buzz" | dropped |
| minphase-blend | minimum phase below 3 kHz, seeded above | HF pulse 3.01 | first "very promising", then "a hiss" | dropped |
| minphase, GAN 0.2 | stronger GAN | mel +20%, STFT +16% | – | dropped at 10k |
| mix050, mix000, xover1500 | crossovers between seeded and minimum phase | HF pulse 2.95–3.98 | "worse than seeded", "buzzier" | dropped |

Two facts came from this step:

- **The GAN is needed.** Without it, the numbers were the best, but the ear rejected the sound.
  A GAN that is too strong (0.2) on this head breaks it.
- **Phase measures did not predict the ear.** HF pulse and RPD came near Kokoro on arms that
  the owner rejected.

### 3. Run 6's durations (#81; 2026-12-03 and 2026-12-04)

Kokoro's durations are one token late against its audio. The set
`full-012-kokoro-f0-phonevoice-durfix` corrects them. The smoke run learned them: word errors
against the aligner have medians of −2 ms (start) and +5 ms (end). The owner made the corrected
durations a part of the next model at once. Run 6 (the ConvNeXt head on this set) to 20k: "a
better pitch… more native speaker". Its low vowels ("O") were better than the harmonic head's.
From here, all arms train on `full-012`.

### 4. convnext-src and the phase loss (#90, PR #96; 2026-12-04)

Three arms tried to make the ConvNeXt head learn the phase. Each trained to 12k on an RTX 4090.

| Arm | Change | Shimmer | HF pulse | Mel | STFT | The ear |
| --- | --- | --- | --- | --- | --- | --- |
| 13-phaseloss | a phase loss (instantaneous frequency and group delay against Kokoro) | 0.198 | 3.39 | 0.2571 | 0.8989 | "It runs" still smears |
| 14-convnext-src | the seeded source's STFT as an input; output phase = source phase + a learned correction | 0.175 | 3.55 | 0.2580 | 0.8465 | "convnext-src is great!" |
| **16-convnext-src-phaseloss** | 14 + phase loss 2.0 | 0.174 | 3.63 | 0.2622 | 0.8485 | "seems to be the winner" |

Kokoro: shimmer 0.156, HF pulse 3.71. Mel and STFT of the ConvNeXt heads are on a different scale
from the harmonic head, so compare them only with each other.

The ear on "It runs" at 12k: "no smear, it's clean. it has like a brown noise but it's not on
uncanny valley". convnext-src keeps run 6's good low vowels and takes clean harmonics from the
source. Arm 16 was picked. Arms 15 (a 2,400-point head FFT), 17 (GAN 0.05) and 18 (stable
features) were cancelled.

### 5. The stability study and f16 (#99, PR #100; 2026-12-04)

The output phase of convnext-src follows the running phase of the source. So it is sensitive to
rounding.

- **f32:** PyTorch on the CPU against CUDA gives 54–76 dB (the ConvNeXt head: about 110 dB).
  Each runtime still gives the same audio on every run. The export check accepts 50 dB.
- **Stable features** (`--src-features stable`): 3 times less sensitive to pitch, but the f32
  parity did not improve. The weak bins of the source STFT set it. Cancelled.
- **f16 weights with f32 math** (as aula's engine does), on 22 texts:

| Weight file | Size | Texts with other durations | SNR median |
| --- | --- | --- | --- |
| all f16 | 17.7 MB | 2 of 22 | 12.0 dB |
| **f16, text side f32** | **21.2 MB** | **0** | 9.3 dB |
| f16, text side and prosody f32 | 22.7 MB | 0 | 66.2 dB |
| f32 | 35.3 MB | (reference) | – |

- **The prosody matter:** with only the text side in f32, the predicted pitch moves by up to
  1 cent. The running phase of the source then moves, and the audio changes (low SNR). With the
  prosody also in f32, the pitch is exact and the SNR is 66 dB.
- **The ear:** "all quants sound the same to me". The owner picked f16 with the text side in f32
  for aula: the smallest file whose durations are equal to f32. The release holds all four files
  (aula#433).

### 6. The scale to 50k and the "berimbau" twang (#101; 2026-12-04)

Arm 16 was scaled from 12k. At 20k the ear said "it improved and it's converging well to very
good". At 40k the owner heard a wobble, "like a berimbau" (a twang), in probe 5 on "not the
first file", and found 12k or 20k better. The owner stopped the scale at 50k. Cost: about $1.45.

### 7. The CPP measure and the diagnosis (#101; 2026-12-04, CPU only)

- **Only the cepstral peak prominence (CPP)** ranked the steps as the ear did. CPP shows how
  regular the comb of harmonics is. Kokoro 1.049; arm 16 at 20k 1.105, at 40k 1.148 (probe 5:
  1.157 and 1.257). Run 6 (no source) is 0.96. The voice became too periodic.
- **The data rejected** other causes: narrow peaks, deep valleys, a pulse, a sharp formant, a
  spectral peak, a ring after phrases, pitch jitter, and frame-rate modulation.
- **A swap test** (the body of one step with the head of another) showed that the rise follows
  the body, mostly frame transformer B.
- At 12k, the phase loss did not cause it: arm 14 and arm 16 had about the same CPP.

### 8. The fix arms 19–25 (#101, PR #102; 2026-12-04 and 2026-12-05)

Each arm trained from 0 to 20k on the RTX 4090, with a milestone every 2k. Arm 20 is the
same-step control.

| Arm | Change from 16 | CPP 20k (probe 5) | Mel 20k | STFT 20k | CPP 50k |
| --- | --- | --- | --- | --- | --- |
| 20 control | none | 1.117 (1.269) | 0.2543 | 0.8334 | – |
| 19 | GAN 0.05 | 1.179 (1.268) | 0.2026 | 0.7571 | – |
| 21 | an aperiodic part (`--source-aperiodic`) | 1.124 (1.107) | 0.2498 | 0.8224 | – |
| 22 | the source only up to 5 kHz (`--harmonic-limit 0.2083`) | 1.027 (1.121) | 0.2590 | 0.7724 | 1.093 |
| **23** | **21 + 22** | **1.021 (1.038)** | 0.2616 | 0.7721 | **1.089** |
| 25 | 23 + GAN 0.05 | 1.103 | – | – | 1.109 |

At 50k: mel and STFT are 0.236 / 0.709 (22), 0.235 / 0.707 (23) and 0.182 / 0.626 (25).

- The 5 kHz source limit does most of the work. The aperiodic part helps probe 5.
- GAN 0.05 gives a much better spectrum, but more twang.
- The twang still grows a little after 20k in every arm.
- Cost: arms 19–23 about $3.10; 22, 23 and 25 to 50k about $5.50.

### 9. The choice of arm 23 (2026-12-05)

At 20k the ear first picked 22 ("src-limit5k is the best"). 22 and 23 then went to 50k, with
25. At 50k: "IDK if I prefer 23 or 25", then "23 seems better for now". A blind A/B test of 23
against 25 gave 5 picks for 23 and 4 for 25: a tie. The owner stopped the test ("too big and
confusing") and picked 23.

### 10. Release v0.2.0 and the 200k scale (2026-12-05)

Release v0.2.0 is arm 23 at 50k, a full release. The scale of arm 23 from 50k to 200k runs on an
RTX 4090, at about 17.6k steps an hour, with renders every 25k. Its cost estimate is about $7.60.

## How the work was run

- **The owner's ear is the judge.** Two tests decide first: probe 0 word 1, "It runs" (the
  harmonic smear), and probe 5, "not the first file" (the twang). The numbers support the ear.
  They do not replace it.
- **The same-step listening page.** The owner asked to compare arms only at the same steps
  (8k, 10k, 12k, 16k, 20k), with Kokoro, run 1 and run 5 as references. The page shows a
  grouped header per run and only the arms in question.
- **Short arms to a key step.** Each arm trained only to the step that decides it: 10k (2k
  steps into the GAN) on the 2070, then 12k or 20k on the 4090. Only the owner extends an arm.
- **The RTX 2070** (the owner's desktop) did the smoke tests (300 steps, a save, a resume to
  400), the renders, the scores, the UI and the debugging, in fp16, at $0. The early harmonic
  runs trained there too.
- **The RTX 4090 pods** (Secure cloud, $0.89/h) only trained, in bf16. The CPU sets the speed of
  this training loop. Pods were created in batches and tested with a single-core loop; a fast
  CPU (Ryzen 9 7950X or EPYC 75F3 class) was kept and the rest were deleted. Checkpoints went to
  Cloudflare R2 (10k milestones only), after Google Drive rate-limited the uploads.
- **Costs on the 4090** (from the run reports): the 2026-12-04 arm search about $5–6 (from
  balance reads, not exact); the scale to 50k about $1.45; arms 19–23 about $3.10; arms 22, 23
  and 25 to 50k about $5.50; the 200k scale about $7.60 (estimate). The 2070 work was $0.
- **Measures that predicted the ear, and measures that did not:**

| Measure | What it is | Did it predict the ear? |
| --- | --- | --- |
| Band periodicity, source share | how periodic each band is; how much power the source gives | Found the #78 fault and the GAN failure. Not a ranking of good arms. |
| Shimmer | frame-to-frame level change of voiced frames | Found the in-phase roughness. Seeded had Kokoro's shimmer, but the ear heard a hiss. |
| HF pulse, RPD | peakiness of the high band; phase pattern of harmonics 2–10 | No. Minimum phase and the blends came near Kokoro, and the ear heard a buzz or a hiss. |
| CPP | regularity of the comb of harmonics | Yes, for the twang. It is now the alert in the scale renders (1.08). |

## Decision

**Run 6 is arm 23.** `scripts/run6.sh` (PR #102) fixes these flags:

```
--head convnext-src --source-phase seeded --gan-ratio 0.7 --phase-loss 2.0 --source-aperiodic --harmonic-limit 0.2083
```

with `--pitch-labels kokoro` (run 5's pitch and voicing) and the set
`full-012-kokoro-f0-phonevoice-durfix` (the corrected durations).

- The ConvNeXt head gets the STFT of a seeded harmonic source at F0 as an input. The output
  phase is the source phase plus a learned correction, so "It runs" is clean.
- The source stops at 5 kHz (0.2083 × Nyquist). Above it the head makes its own phase.
- An aperiodic part, with a fixed hashed phase, puts non-periodic sound between the harmonics.
- The phase loss (weight 2.0) and GAN ratio 0.7 stay.
- All of it is deterministic: no noise input and no sampling.

**The weight files.** The release holds four: f32, all f16, f16 with the text side in f32, and
f16 with the text side and the prosody in f32. **aula uses f16 with the text side in f32**
(21.2 MB). Its durations are equal to f32 on all the texts we tested.

**Still open:**

- A small twang remains: CPP 1.089 at 50k (Kokoro 1.049). The 200k scale shows if it grows.
- The aula engine work: the `convnext-src` head (the seeded source, a forward DFT, the source
  input layer, the aperiodic part and the output phase rotation) with a parity limit of about
  50 dB; one dtype for each tensor in the weight file; aula#539 (drop the two timing
  workarounds); the pin by URL and SHA-256.

## Consequences

- "It runs" is clean, and the low vowels stay as good as run 6's.
- The parity with PyTorch is about 50–76 dB, not about 110 dB as for the old head. The engine
  check must use this limit.
- The f16 file is not byte-identical with f32. The byte-parity check uses an ONNX reference with
  the dequantized weights.
- The engine must compute the source in float32 (float64 for the running phase), and must read
  one dtype for each tensor.
- The model is a little slower to train (about 1.5–1.8 steps/s with the GAN on the 2070, against
  2.1 for run 6) and has more parameters (the source input layer alone is about 462,000).
- All new flags are off by default. Old checkpoints load and sound the same.

## Alternatives rejected

- **A loss or a larger head only** (more STFT weight, a 2,400-point head FFT, more steps): they do
  not give the head the phase. Arm 13 (phase loss alone) still smeared. Arm 15 was cancelled.
- **The harmonic head** (gain × source + aperiodic) with any source phase: in phase was rough,
  seeded had an "old phone" hiss, minimum phase had a buzz, blends had one or the other.
- **No GAN:** the best numbers, but the ear rejected it.
- **A stronger GAN (0.2) on the harmonic head:** mel +20–26%, more shimmer.
- **Arm 25 (GAN 0.05):** the best spectrum, but more twang, and no clear difference by ear.
- **Arm 22 (5 kHz limit only):** close to 23; 23 was better on probe 5.
- **Stable source features:** no gain in f32 parity.
- **A full source-filter or DDSP head** (as run 3, tiny-voca's head): mel and STFT 15–23% worse.
- **Kokoro's decoder (hn-NSF + iSTFTNet):** too large and too slow for the browser.
- **All-f16 weights:** 2 of 22 texts move by one frame (12.5 ms), so aula's word times move.

## Lessons on process

- **Ask the ear early, and trust it over the measures.** HF pulse and RPD sent several arms
  forward that the ear rejected. Find a measure that ranks like the ear (CPP, here) before you
  use it to choose.
- **Test a cause before you claim it.** The first cause of the GAN failure (the pulse peak) was
  wrong. Run A showed it in one cheap run.
- **Check a pick at a later step before the scale.** The twang came only after 20k. A 30k–40k
  look at the winner, with a same-step control, would have found it before the scale.
- **Change one thing at a time, and keep the hardware and the data equal.** Some early tables
  put fp16 runs on the 2070 next to bf16 runs on the 4090, and `full-011` next to `full-012`.
- **Keep the A/B test small.** One pair, one fixed letter per model, one pick. The first blind
  test was too big and the owner dropped it.
- **Keep the machinery small.** One monitor, one queue, no extra watchers. Save milestones every
  2k on the arms, and send only the 10k milestones to remote storage.
- **Write the result into the issue at once.** The issues (#85, #90, #101) and this ADR hold the
  record. Comments on chat alone get lost when the context is compacted.

## References

- Issues: #78 (the smear), #84 (the next model), #85 (the voiced limit and the GAN), #88 (source
  phases), #90 (the research), #99 (stability and f16), #101 (the twang and the choice).
- PRs: #89, #94, #95 (closed source phase arms), #96 (convnext-src, in #102), #100 (f16 tools),
  #102 (run 6, merged).
- aula#433: the weight format for aula.
- `docs/model.md`: the head, the phase arms and the export.
