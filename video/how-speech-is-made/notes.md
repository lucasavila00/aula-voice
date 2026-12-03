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
- **No noise:** the model has no noise input. The same tokens and the same values give the same wave. This is the ConvNeXt head, which run 1 uses (`Config.head` default, `samples.py` `CONFIG = Config()`); the source-filter head of run 3 has a noise branch (`docs/model.md`).
- **Size:** `parameter_counts` gives 8,366,006 parameters: about 1.6M in the text encoder, 0.12M in the duration predictor, 0.8M in frame transformer A with the prosody layers, 2.0M in frame transformer B, 3.8M in the head. `exports/v0.1.3/model.safetensors` is 33.5 MB at fp32, so about 17 MB at fp16 (`../src/aula_voice/export.py`, `to_fp16`).
- `../README.md`: the model is a small student of Kokoro that runs in a web browser, and aula narrates its videos in the browser (with Kokoro or tiny-voca today; this repository trains the student for that). The README status line "Nothing is trained yet" is out of date (release v0.1.3 exists): do not quote it.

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
- The head hardly uses the voicing in run 1: all voiced gives 0.08 and none voiced gives 0.23, both smaller than a flat pitch (0.37). The video does not say how the sample sounds (it has no audio); it says only the measured distance. This is a result of this checkpoint on this sentence, not a claim about the idea of voicing.
- No audio plays in the video: aula chapters cannot embed audio yet (lucasavila00/aula#514). The video draws the curves of the samples. The WAV files are made, not committed (`exports/` is ignored).

## The teacher (`../src/aula_voice/data/kokoro.py`, `../src/aula_voice/data/prosody.py`, `../docs/model.md`)

- The student learns from Kokoro v1.0, voice `bf_emma`: its audio, its token durations and its pitch labels (`../docs/model.md`: "The student keeps tiny-voca's acoustic model", "The pitch labels").
- Runs 0 to 3 learn pitch and voicing from a pitch tracker on Kokoro's audio: pYIN (runs 1 and 3) or RMVPE (run 2). Run 4 learns from Kokoro's own F0 curve, an extra output of the Kokoro graph (`../docs/model.md`, issue #63).
- The tracker differences in the sample: for "We walked along the river until it got dark." (`teacher-kokoro` in `curves.json`), Kokoro's own F0 curve is voiced to frame 160 (one gap, at frame 28), but the wave peak there is 0.03 or less from frame 154 and 0.00 on frames 157-160: its curve is voiced over almost silent frames (its sine source stays on in consonants, `docs/model.md`). These are differences from Kokoro's own curve, not proven errors. pYIN's last voiced stretch is frames 135-152, so it is unvoiced for 8 frames (153-160, a tenth of a second); it also has gaps in the middle (frames 21-30, 81-85, 95-100, 112-134). RMVPE gives 192.2 Hz at its last voiced frame 154, where Kokoro has 151.0 Hz, then is unvoiced for 6 frames (155-160).
- `../docs/model.md` says "Most of the largest moves are fast falls at the end of a voiced stretch" of Kokoro's curve.
- Kokoro's duration windows are one token late: the window of token i holds the sound of token i + 1 (`../src/aula_voice/data/phonevoice.py`, issue #70).
- Kokoro-82M is licensed Apache-2.0 (`../README.md`, License). `../NOTICE` lists the code and weights of other projects that aula-voice uses.

## Facts measured by the chapter writers (checked by the reviewers)

- **Parameters** (`parameter_counts`): total 8,366,006; text encoder 1,588,864; duration predictor 123,777; frame transformer A with the prosody layers 795,971; frame transformer B 1,985,984; head 3,836,082; embeddings 35,328. The head has an input convolution (195 to 256 channels, kernel 7), 8 ConvNeXt blocks of 397,056 parameters each (3,176,448 together), two LayerNorms and an output layer (256 to 1,202). `tests/test_source_filter.py` pins the head count. The window of the inverse STFT is 4 hops (`Config.__post_init__`: `n_fft == 4 * hop`); 601 = `n_fft // 2 + 1`.
- **Pitch:** the flat pitch 184.7 Hz is the mean of the log pitch of the voiced frames (the mean in hertz is 186.3 Hz). Octave up and down are exactly times 2 and times 0.5 on the voiced frames. In `end-plain` the last 32 voiced frames run from frame 47 to frame 110 (64 frames, 0.8 s), because there are gaps between them (frames 59 to 63, 68 to 86 and 93 to 100). The bend is linear over the voiced frames only (`end_pitch`). `end-plain`, `end-fall` and `end-rise` end at 109.1, 77.1 and 173.2 Hz. The model makes a pitch value for every frame; the gaps in a pitch curve are only how `samples.py` draws it (`hz()` gives `null` where a frame is unvoiced).
- **Voicing:** 109 of the 218 frames of `main-plain` are voiced, in 9 pieces (one piece is a single frame, frame 69). The vowel rule raises the voiced logit of every vowel frame (`clamp_min(2.0)`) before `hard_prosody`. The edits `main-voicing-all` and `main-voicing-none` replace the voicing after the vowel rule. The training rule for the labels is in `data/phonevoice.py` (`UNVOICED`: p, t, k, f, s, and other sounds). In the plain sample the voiced frames do not line up token by token (the model's lengths are noisy), so the video makes no claim for single tokens.
- **Energy:** the clamp is -4.5 to 3. In `main-plain` the energy and the peak of the wave go up and down together (rank correlation 0.93 over the 218 frames; Pearson 0.68 over all frames and 0.78 over the voiced frames). In `main-energy-flat` all 109 voiced frames get 0.92. In the voiced frames, the highest peak falls from 0.77 to 0.40. The peak is lower in 85% of the voiced frames whose plain energy is above the median (54 frames, mean change -0.11) and higher in 73% of those below it (52 frames, +0.07). The unvoiced frames change much less (mean change 0.013, against 0.104 in the voiced frames).
- **Teacher curves:** `teacher-run1` and `teacher-run2` are on their own plans of 227 frames; Kokoro has 222. Kokoro's F0 has one gap in the sentence, the curves of `teacher-run1` and `-run2` have five and six. Kokoro's own curve has an 11 Hz value at frame 29, which the kit draws at the 60 Hz floor of its axis.
- **Durations** (chapter 2; `main-plain` and `main-durations-equal`, both 218 frames after the start pad is cut to 4 frames): in `main-plain` the last two tokens before the end pad are `f` with 47 frames (frames 153 to 199) and `.` with 16 frames (frames 200 to 215); the vowel `ɛ` of "fresh" has 6 frames (frame 58) and the first `ð` has 2. The last voiced frame is 149 in `main-plain` and 205 in `main-durations-equal`. The wave of `main-plain` is flat (peak below 0.005) from frame 164; that of `main-durations-equal` runs to frame 208. The energy of `main-plain` has its lowest value before the end at frame 69 (-1.26) and is below -3 from frame 182 (inside the `f` box); the energy of `main-durations-equal` has dips below 0 before the end (-0.98 at frame 45, -2.26 at frame 104, and short dips at frames 132 to 133, 165 to 166 and 180 to 182), then falls from frame 204 (-0.0) to below -3 from frame 213. In `main-durations-equal` every token between the pads has 5 frames up to the second `ð` (frame 159) and 4 frames from the second `ə` (frame 164); the pads keep 4 and 2 frames.
- **The mel distance** is introduced in chapter 4 (voicing). Chapter 5 uses it again without defining it again.

## Where the code and issue 64 differ

- The issue, `README.md` (line 3) and `docs/model.md` say "about 8.5M parameters". `parameter_counts` gives 8,366,006: about 8.4 million.
- The issue says voicing "all frames unvoiced (a whisper)". The mel distance of this edit is small (0.23, less than a flat pitch, 0.37): the spectrogram changes little (see above). The video does not describe the sound.
- The issue says the video plays the samples. aula cannot play audio in a chapter yet (aula#514), so the video shows the curves only.
- The issue says "Kokoro, run 1 and run 2". Run 2 is not in a release, so its sample comes from a local checkpoint.
