# Notes: how the narrator makes speech

The sources of the video "How Speech Is Made". Each paragraph of a chapter names the files below in `sources`. The paths start in `video/`, the folder where `aula check` runs. The code of `src/aula_voice/` on `main` is the source of truth. Issue #64 is the request for the video. Where the code and the issue differ, the video follows the code (the list at the end).

## The model (`../src/aula_voice/model.py`, `../src/aula_voice/config.py`)

- The model is `Student`. It takes the tokens of Kokoro's token table, with a pad token at each end, and one voice, `bf_emma`.
- **Encoder:** a transformer gives one state to each token (`Student.encode`).
- **Durations:** the duration predictor gives each token a number of frames, `round(expm1(output))`, at least one (`predict_durations`). A frame is 300 samples at 24 kHz: 12.5 ms, 80 frames each second (`Config.sample_rate`, `Config.hop`).
- **Expand:** each token state is repeated for as many frames as its duration (`expand`).
- **Frame transformer A and the prosody head:** for each frame, three values: the log of the pitch against 200 Hz, a voiced logit and a normalised log energy (`predict_prosody`, `prosody_head`). `hard_prosody` limits the pitch to log values from -2.0 to 1.5, makes the voicing 0 or 1 (logit above 0), and limits the energy.
- **The vowel rule:** a frame of a vowel token is voiced (`vowel_tokens`, `synthesize`). Run 1 has it on.
- **Frame transformer B and the head:** frame transformer B takes the state of A and the three values. The head (`Head`, 8 ConvNeXt blocks, 256 channels) gets the state of B and the three values again. It gives a log magnitude and a phase for each of 601 frequency bins, and an inverse STFT makes the wave (window 1,200, hop 300).
- **No noise:** the model has no noise input. The same tokens and the same values give the same wave.
- **Size:** `parameter_counts` gives 8,366,006 parameters: about 1.6M in the text encoder, 0.12M in the duration predictor, 0.8M in frame transformer A with the prosody layers, 2.0M in frame transformer B, 3.8M in the head. `exports/v0.1.3/model.safetensors` is 33.5 MB at fp32, so about 17 MB at fp16 (`../src/aula_voice/export.py`, `to_fp16`).
- `../README.md`: the model runs in a web browser, and aula narrates its videos with it.

## The checkpoint (`../src/aula_voice/samples.py`, `RELEASE`)

- Main names no checkpoint for the samples. The latest release is `v0.1.3` of lucasavila00/aula-voice: run 1 at 300,000 steps. The samples use its raw fp32 weights, pinned by SHA-256 (`model.safetensors` 122b3602c825f3ae23e23d44239da3641d14fb83bedec230f8e23952836b9e20).
- Run 2 has pitch labels from RMVPE. Its checkpoint is not in a release. The sample of run 2 comes from the local checkpoint at 100,000 steps and is only for the video's comparison.

## The samples (`../src/aula_voice/samples.py`, `curves.json`)

- `python -m aula_voice.samples` runs the model on three sentences that are not in aula's `projects/`: "She keeps the fresh bread on the top shelf." (main), "The train comes at six." (end) and "We walked along the river until it got dark." (teacher). It writes WAV files, one JSON file for each sample and `manifest.json` with the SHA-256 of each file. Two runs give the same files.
- `curves.json` is the data of all samples: the pitch in Hz (`null` where the frame is not voiced), the voicing (0 or 1), the energy, the peak of the wave in each frame, and the tokens with their first frame and their length in frames. The first frame of a sample is 4 frames before the first token (0.05 s).
- The edits change one input of the head, or the durations:
  - `main-durations-equal`: every token between the two pads has the same length (4 or 5 frames); the pads keep their length. The total is the same, 218 frames after the start pad is cut to 4 frames.
  - `main-pitch-flat`: all voiced frames get 184.7 Hz, the mean of the pitch. `main-pitch-octave-up` and `-down`: 12 semitones more or less on the voiced frames.
  - `main-voicing-all` and `main-voicing-none`: all frames voiced, or no frame voiced.
  - `main-energy-flat`: all voiced frames get one energy, the median of the voiced frames.
  - `end-fall` and `end-rise`: the pitch changes in a straight line over the last 32 voiced frames (0.4 s): 6 semitones down, or 8 semitones up. At the end, `end-plain` is at 109 Hz, `end-fall` at 77 Hz, `end-rise` at 173 Hz.
- `mel_distance` in `curves.json` is the mean absolute difference between the log mel spectrogram of the sample and of the plain sample of the same sentence (`mel_distance` of `samples.py`). It is only in samples with the durations of the plain sample. The numbers: pitch flat 0.37, octave up 0.51, octave down 0.52, voicing all 0.08, voicing none 0.23, energy flat 0.57; end fall 0.11, end rise 0.14.
- The head hardly uses the voicing in run 1: all voiced gives 0.08 and none voiced gives 0.23, both smaller than a flat pitch (0.37). The sample "voicing none" is not a whisper. This is a measured result of this checkpoint, not a claim about the idea of voicing.
- No audio plays in the video: aula chapters cannot embed audio yet (lucasavila00/aula#514). The video draws the curves of the samples. The WAV files are made, not committed (`exports/` is ignored).

## The teacher (`../src/aula_voice/data/kokoro.py`, `../src/aula_voice/data/prosody.py`, `../docs/model.md`)

- The student learns from Kokoro v1.0, voice `bf_emma`: its audio, its token durations and its pitch labels (`../docs/model.md`: "The student keeps tiny-voca's acoustic model", "The pitch labels").
- Runs 0 to 3 learn pitch and voicing from a pitch tracker on Kokoro's audio: pYIN (runs 1 and 3) or RMVPE (run 2). Run 4 learns from Kokoro's own F0 curve, an extra output of the Kokoro graph (`../docs/model.md`, issue #63).
- The label errors in the sample: for "We walked along the river until it got dark." (`teacher-kokoro` in `curves.json`), Kokoro's F0 is voiced to the end of the last word. In the last voiced stretch, pYIN marks 7 frames unvoiced and RMVPE gives one wrong value (192 Hz where Kokoro has 151 Hz) and then 5 frames unvoiced.
- `../docs/model.md` says "Most of the largest moves are fast falls at the end of a voiced stretch" of Kokoro's curve.
- Kokoro's duration windows are one token late: the window of token i holds the sound of token i + 1 (`../src/aula_voice/data/phonevoice.py`, issue #70).
- Kokoro-82M is licensed Apache-2.0 (`../README.md`, License). `../NOTICE` lists the code and weights of other projects that aula-voice uses.

## Where the code and issue 64 differ

- The issue says "about 8.5M parameters". `parameter_counts` gives 8,366,006: about 8.4 million.
- The issue says voicing "all frames unvoiced (a whisper)". The run 1 head does not whisper: the sound hardly changes (see above).
- The issue says the video plays the samples. aula cannot play audio in a chapter yet (aula#514), so the video shows the curves only.
- The issue says "Kokoro, run 1 and run 2". Run 2 is not in a release, so its sample comes from a local checkpoint.
