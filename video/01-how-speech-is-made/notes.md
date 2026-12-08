# Notes: how the narrator makes speech

The sources of the video "How Speech Is Made". Each paragraph of a chapter names the files below in `sources`. The paths start in `video/`, the folder where `aula check` runs. The source of truth is the **current** code (`src/aula_voice/`) and `docs/model.md`. The arch note is cited only for mechanisms that still exist. Research history stays in the docs. Issue #64 is the request for the video.

## The model (`../src/aula_voice/model.py`, `../src/aula_voice/config.py`, `../docs/arch/run-6-arm-23.md`)

- The model is `Student`. It takes the tokens of Kokoro's token table, with a pad token at each end, and one voice, `bf_emma`.
- **Front end:** Kokoro's own: **misaki** British G2P with **eSpeak NG** `en-gb` for unknown words, then Kokoro's token table (`docs/model.md`).
- **Inputs:** token ids, voice / speaker id (`bf_emma` in these samples), and **speed** (`docs/arch/run-6-arm-23.md`). Speed **1.0** keeps the predicted durations.
- **Encoder:** token embeddings plus the voice embedding go into a text encoder; it gives one state to each token (`Student.encode`).
- **Durations:** the duration predictor gives each token a number of frames, `round(expm1(output))`, at least one (`predict_durations`). Audio is **24 kHz**. A frame is 300 samples at 24 kHz: 12.5 ms, 80 frames each second. One Kokoro duration frame (**600** samples) is exactly **two** student frames (`docs/model.md`). Release v0.2.0 uses **own-sound** duration labels (`Config.duration_labels`, `docs/model.md`): each token's window holds that token's sound (`full-012-…-durfix`).
- **Expand:** each token's encoder state is repeated for as many frames as its duration; expand also marks each frame's place inside its token and adds the frame voice embedding again (`expand`). That frame sequence is what the next net reads. When only the lengths change (equal-duration samples), expand rebuilds the sequence, so pitch, voicing and energy are predicted again on the new timeline.
- **Frame transformer A and the prosody head:** `prosody_stack` + `prosody_head` predict, for each frame, three values from the expanded sequence: the log of F0 against 200 Hz, a voiced logit and a normalised log energy. `hard_prosody` limits the pitch to log values from -2.0 to 1.5, makes the voicing 0 or 1 (logit above 0), and limits the energy.
- **The vowel rule:** off for this release (`Config.voiced_vowels` false; empty `vowel_ids` in `config.json`). Voicing labels come from the phonemes (`docs/model.md`).
- **Frame transformers and the head:** frame transformer A predicts the three curves; frame transformer B (`acoustic_stack`) mixes the Expand timeline with those curves into the body input. The head is **`convnext-src`** (ADR-001, arch doc): it gets the STFT of a seeded harmonic source at F0, plus an aperiodic part, then an inverse STFT. This video treats the head as the grey box that turns the three curves into the wave; it does not open A/B or the head's inside.
- **No noise:** the same tokens and the same values give the same wave (arch: "The output is the same on every run: no noise input, no sampling.").
- **Size:** `parameter_counts` on the release Student gives **8,982,287** parameters: embeddings 35,328; text encoder 1,588,864; duration predictor 123,777; frame transformer A with prosody 795,971; frame transformer B 1,985,984; head **4,452,363**. aula loads the fp32 **`model.safetensors`** of the release (34,108,276 bytes in v0.2.13 ≈ 34.1 MB), with every weight in full precision. Weight-file detail lives in the learning-and-shipping project.
- aula narrates its videos with this model: aula-voice is the only narrator of aula (aula main + release notes for aula 0.8.0 / aula-voice v0.2.0).

## The checkpoint (`../src/aula_voice/samples.py`, `RELEASE`)

- The samples use release **`v0.2.0`** (run 6, arm 23, step 50,000, head `convnext-src`). Pinned SHA-256: `model.safetensors` `03bdd37a34c50ec7a9b0668bdeb22ec8db0c42eb430a1c49bbdc9c09d4a7c91d`, `config.json` `340eefd2b52b2b3579ff9305414b614cd59437af92952d7815b1dc136e93680d`.
- `teacher-run2` in the samples is release **v0.1.3** (the older ConvNeXt head), for a same-sentence comparison used in the learning-and-shipping project; this pipeline video mainly uses `main-*` and `end-*`.

## The samples (`../src/aula_voice/samples.py`, `curves.json`)

- `python -m aula_voice.samples` runs the model on three sentences that are not in aula's `projects/`: "She keeps the fresh bread on the top shelf." (main), "The train comes at six." (end) and "We walked along the river until it got dark." (teacher).
- `curves.json` holds the pitch in Hz (`null` where unvoiced), voicing, energy, wave peak per frame, and tokens with start/length. The first frame of a sample is 4 frames before the first token (0.05 s).
- Edits in `samples.py` keep the plan's hidden / prosody path and **override** one input of the head (or the durations) in `speak()` before `decode`: pitch, voicing or energy. They are probes that show the head consumes that curve as an input. Flat pitch = mean predicted pitch on voiced frames. Octave = add ±12 semitones in log space. End bend = linear change on the last 32 voiced frames.
- **Measured mel distances** (mean abs log-mel vs the plain sample of the same sentence), on this checkpoint and these sentences: pitch flat **0.46**, octave up **0.40**, octave down **0.35**, voicing all **0.10**, voicing none **0.10**, energy flat **0.30**; end fall **0.19**, end rise **0.24** (rounded to two decimals in narration).
- **Voicing on `convnext-src`:** the override is applied correctly in `speak()` (ones / zeros before `decode`). The harmonic **source** reads only `condition[..., 0]` (pitch); it ignores voicing. Voicing still reaches `prosody_projection` and the head trunk. The wave changes, but weakly (mel ≈ 0.10; SNR vs plain ≈ 15–17 dB). Pitch and energy overrides move the wave much more. The older `HarmonicHead` gated the aperiodic part with voicing (`voiced_limit`); this release's head does not. The chapter reports that small mel distance; it does not claim a whisper or a clear audible change.
- The video plays samples with `embed`. The WAV files are in `01-how-speech-is-made/samples/` with SHA-256 in `manifest.json` (`tests/test_video_samples.py`). Override samples must stay clear of the plain sample by a minimum mel distance (`tests/test_video_samples.py`).
- The project builds with published `@beff/aula` **0.8.0** (`video/package.json`).

## Facts measured on the regenerated samples (v0.2.0)

- **main-plain:** 218 frames; **91** voiced, in **7** pieces. Flat pitch on voiced frames: **183.7 Hz**.
- **end-plain / fall / rise:** last voiced pitch **155.7 / 110.1 / 247.2 Hz** (fall −6 semitones, rise +8 over the last 32 voiced frames).
- **Teacher lengths:** Kokoro 222 frames of pitch labels; student (v0.2.0) plan 228 frames; older student (v0.1.3) 227 frames.

## Where the code and issue 64 differ

- ADR-001 chooses run 6 / v0.2.0 with head `convnext-src`. **This video set follows that release** (not run 1 / v0.1.3).
- The issue and older README said "about 8.5M parameters". The release Student has **8,982,287** (about 9.0 million).
- The issue says voicing "all frames unvoiced (a whisper)". That is false for this head: the samples are not whispers. The video reports the measured mel distance (~0.10) and that the source follows pitch alone.
- Do not quote the README status line "Nothing is trained yet" or "Kokoro or tiny-voca today".
