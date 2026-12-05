# Notes: the head (convnext-src)

The sources of the video "The Head". Each paragraph names the files below in `sources`. Paths start in `video/`, where `aula check` runs. The source of truth is ADR-001, the arch doc and the code on `main`.

## Why the plain ConvNeXt head failed (`../docs/adr/001-run-6-narrator-head.md`)

- Runs 1 to 5 used a head of 8 ConvNeXt blocks, then magnitude and phase for each of 601 bins, then an inverse STFT (window 1,200, hop 300, 24 kHz).
- On probe 0 ("It runs…"), from 0.111 s to 0.4 s: Kokoro had clean harmonic lines up to 5–7 kHz; run 1 at 100k broke above about 2.5 kHz; run 5 at 100k was thin and irregular above 3 kHz.
- Energy above 4 kHz: Kokoro −19 dB; run 1 −12 dB; run 5 −21 dB.
- A harmonic must move its phase by 2π × f × 300 / 24,000 from frame to frame. An error of 10 Hz is about 1/8 of a cycle; the overlap-add then smears the harmonic.
- No loss sees this phase: mel, STFT magnitudes and the discriminators see magnitudes or short waveforms. Above about 2 kHz, one mel band holds many harmonics.
- More steps did not help: run 5 from 10k to 100k did not change the 4–8 kHz band.
- Band periodicity 4–8 kHz: runs 1 and 5 about 0.273 (below random phase 0.277); Kokoro 0.299.
- The owner made this a gate: no release and no full run until the harmonics are fixed in a smoke run.
- Harmonic-head arms (gain × source + aperiodic, with in-phase, seeded, minimum-phase and blend variants) fixed the lines on measures in places, but the owner's ear rejected them (roughness, hiss or buzz in the ADR). Phase loss alone on the plain ConvNeXt head (arm 13) still smeared "It runs".

## The chosen head: convnext-src (`../docs/arch/run-6-arm-23.md`, ADR Decision, `../docs/model.md`, `../src/aula_voice/model.py`)

Release **v0.2.0** is run 6 **arm 23** at step **50,000**. Head flags:

`--head convnext-src --source-phase seeded --source-aperiodic --harmonic-limit 0.2083`

(with `--phase-loss 2.0` and `--gan-ratio 0.7` in training).

1. **Source.** Sum of harmonics at the predicted F0 (clamped to 50–600 Hz). Harmonic k starts at phase 2π·hash32(20261203 + k)/2³². Harmonics go up to **5 kHz** only (`harmonic_limit` 0.2083 × 24 kHz). The phase of F0 is summed in float64.
2. **Source STFT.** Window 1,200, hop 300, 601 bins, frame for frame with the output. Bins above 5,040 Hz get no source. Features per bin: scaled log magnitude, cos and sin of the phase (3 × 601).
3. **Trunk.** `head.embed` (195 → 256, kernel 7) takes body B plus pitch, voicing and energy. `head.source_in` (1,803 → 256) adds the source features. Then 8 ConvNeXt blocks (256 channels, inner 768, kernel 7), a layer norm and `head.out` (256 → 1,803).
4. **Output spectrum.** For each bin: exp(log magnitude) × e^(i·phase correction) × the source phasor, plus exp(aperiodic log magnitude) × a fixed phase table (2π·hash32 of frame mod 256 and the bin). Magnitudes clipped at exp(6).
5. **Inverse STFT** (window 1,200, hop 300) gives the audio.

So the phase of each harmonic follows F0; the head learns a smooth correction. Above 5 kHz, and in the aperiodic part, the head makes its own sound. There is **no noise input** and **no sampling**: the same tokens give the same wave.

## ONNX export (`../docs/model.md` Export + ONNX of convnext-src; ADR Consequences)

- One ONNX graph, **opset 17**.
- Inverse STFT as a **transposed convolution** with fixed weights (ONNX has no inverse STFT operator).
- For **convnext-src**, only the **seeded** source exports.
- Running phase of the fundamental: **CumSum** in float64.
- Export parity check accepts about **50 dB** for this head (`EXPORT_MIN_SNR_DB_SOURCE`), against about **110 dB** for the plain ConvNeXt head.

## Size

- Whole Student: **8,982,287** parameters (`docs/arch/run-6-arm-23.md`).
- Head `head.*`: **4,452,363** parameters.

## The choice and what was rejected (ADR Decision, Alternatives, Consequences)

- **Decision:** run 6 is arm 23 with the flags above; release v0.2.0 is that arm at 50,000 steps.
- **Rejected (summary):** a loss or a larger head only (arm 13 still smeared; arm 15 cancelled); the harmonic head with any source phase; no GAN; a stronger GAN (0.2) on the harmonic head; arm 25 (more twang by CPP / ear pick for 23); arm 22 alone (close; 23 better on probe 5); stable source features (no f32 parity gain); a full source-filter / DDSP head; Kokoro's decoder (too large/slow); all-f16 weights (2 of 22 texts move by one frame).
- **Consequences:** "It runs" is clean and low vowels stay as good as run 6's. Parity with PyTorch is about **50–76 dB**, not about **110 dB** as for the old head. The engine check must use this limit. The model is a little slower to train and has more parameters (the source input layer alone is about 462,000). All new flags are off by default.

## How the work was run / lessons (ADR)

- The owner's ear is the judge; numbers support it.
- Same-step listening page for arm compares.
- **RTX 2070** for smoke / renders / scores at **$0**; **RTX 4090** for training.
- **CPP** predicted the twang; **HF pulse** and **RPD** did not.
- Lessons spoken here: ask the ear early; change one thing at a time.
