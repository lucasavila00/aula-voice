# Notes: learning and shipping

The sources of the video "Learning and Shipping". Each paragraph names the files below in `sources`. Paths start in `video/`, where `aula check` runs. The source of truth is the **current** code, exported student config, `docs/model.md` and the arch note where they describe mechanisms that still exist. Research history (runs, arms, release gates) stays in the docs and is not spoken in the video.

## The teacher (`../docs/model.md`, arch Training, exported config)

- The student of this video is the **current** model: head **`convnext-src`**, seeded source, aperiodic on, own-sound durations, vowel rule off.
- It learns from **Kokoro v1.0**, voice **`bf_emma`** (Apache-2.0).
- **Pitch labels:** `--pitch-labels kokoro` — F0 from Kokoro's own curve; voicing from the phonemes (`docs/model.md`).
- **`Config.voiced_vowels`:** **false** (empty `vowel_ids`).
- **Durations:** data set `full-012-kokoro-f0-phonevoice-durfix`. **`Config.duration_labels`:** **`own-sound`** — each token's window holds that token's sound (the durfix set corrects Kokoro's one-token-late windows).
- Labels in training also include Kokoro's audio for the mel / STFT / GAN losses (arch Training table).
- **Teacher samples in `curves.json` / `samples/`:** `teacher-kokoro` (Kokoro + tracker curves for docs); `teacher-run1` is the **current** student sample (file name kept for embeds). Lengths: Kokoro 222 frames; student plan 228.

## Duration word errors (`../docs/model.md`)

- With the durfix labels and no shift, word errors against the aligner have medians of **−2 ms** (start) and **+6 ms** (end).
- The smoke run that learned those durations (run 5's recipe on the new set, 10k steps) has medians of **−2 ms** (start) and **+5 ms** (end) on its own audio.

## Training (arch Training table; `scripts/run6.sh`)

| Setting | Value |
| --- | --- |
| Data | `full-012-kokoro-f0-phonevoice-durfix` (~25 h Kokoro `bf_emma`) |
| Labels | `--pitch-labels kokoro` |
| Head flags | `--head convnext-src --source-phase seeded --source-aperiodic --harmonic-limit 0.2083` |
| Loss weights | duration 1, pitch 2, pitch spread 2, voicing 1, energy 1, mel head 2, STFT 2, mel 10, phase 2.0 |
| GAN | `--gan-ratio 0.7`, from step **8,000** with a ramp of 3,000 steps; **feature matching 30**; **2 crops of 8,192** samples |
| Teacher forcing | held 3,000 steps, then ramped off over 7,000 |
| Optimizer | AdamW, betas (0.8, 0.99), lr 3e-4, **warmup 1,000**, **half-life 100,000**, **gradient clip 10** |
| Batch | at most 12,800 frames and 16 utterances |
| Precision | bf16 on an RTX 4090 |
| Seed | **20261201** |
| Milestones | every 2,000 steps to 20k, then every 10,000 steps |

Schedule detail tables stay in the arch doc; the video only speaks the recipe headline.

## Metrics (`../docs/arch/run-6-arm-23-metrics.csv`, arch "Training metrics so far")

From the CSV (arm 23 milestones):

| step | mel | STFT | CPP |
| ---: | ---: | ---: | ---: |
| 8,000 | 0.2275 | 0.7538 | 1.093 |
| 12,000 | 0.2654 | 0.7885 | 1.016 |
| 20,000 | 0.2616 | 0.7721 | 1.021 |
| 50,000 | 0.2350 | 0.7070 | **1.089** |
| Kokoro | — | — | **1.049** |

- The GAN starts at 8k, so mel and STFT **rise at 12k** and then fall again (arch).
- **CPP** (cepstral peak prominence) is the measure that follows the owner's "twang". Above Kokoro's **1.049** is more twang. At 50k, arm 23 CPP is **1.089**.
- A small twang remains open (ADR Decision).
- **Expected quality** (`docs/model.md`): clearly better than tiny-voca; a bit below Kokoro (less consonant detail, flatter prosody in questions and long sentences). The largest risk is a **metallic** sound from adversarial training of a small head; the plan has a fallback. The video states the plan's target, not how a sample sounds.
- **Pitch stress test** (`docs/model.md`): probe 0 measures pitch error and glide against Kokoro's F0 on fixed durations. It is a measure idea for this video, not a listening claim.

## Weight files (release v0.2.12)

| File | Bytes |
| --- | ---: |
| `model.safetensors` | **34,108,276** (~**34.1 MB**, all f32) — **aula uses this** |

A release holds only the fp32 files (#149). aula loads `model.safetensors`, with every weight in full precision. The math is in f32.

## Size and shipping

- Whole Student: **8,982,287** parameters; head **4,452,363** (arch network table). Parts: embeddings 34,368; encoder 1,588,864; duration 123,777; frame inputs 960; prosody stack 794,624; prosody head 1,347; acoustic stack 1,985,984; head 4,452,363. Frame A with prosody = 795,971.
- No noise input, no sampling: the same tokens give the same wave (arch Inputs and outputs).
- The sample script runs on one thread and writes a SHA-256 of each file in a manifest (`samples.py`, `tests/test_samples.py`).
- The model runs in a web browser. aula **0.8.0** narrates with aula-voice **v0.2.0** (`video/package.json`, release notes / ADR).
