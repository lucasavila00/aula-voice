# The model

The student keeps tiny-voca's acoustic model and replaces its sound head. The research and the choice are in [aula#405](https://github.com/lucasavila00/aula/issues/405).

| Part | Choice | Parameters |
| --- | --- | --- |
| Text encoder, duration predictor, frame transformers A and B, pitch, voicing, energy | tiny-voca, unchanged (192 channels) | about 4.5M |
| Head | 8 ConvNeXt blocks (256 channels, 768 inside), then magnitude and phase, then an inverse STFT. Its input is the output of frame transformer B, with the predicted pitch, voicing and energy | about 4M |
| Total | | about 8.5M |

- **Audio:** 24 kHz, Kokoro's rate. George has 48 kHz ("The training at 48 kHz" below). At 24 kHz the hop is 300 samples and the window is 1,200. One Kokoro duration frame (600 samples) is exactly two student frames, so Kokoro's durations are whole-number labels.
- **Voice:** one, `bf_emma`. The voice input stays, so another Kokoro voice can be added later.
- **Front end:** Kokoro's own: misaki's British G2P with eSpeak NG `en-gb` for unknown words (in aula's engine, byte-equal to Python misaki 0.9.4), then Kokoro's token table. Stress marks and punctuation are tokens with durations.
- **The same text gives the same audio.** A voice may sample ("The predictor that samples" below): its noise is a function of the text, and not an input.
- **Size:** about 34 MB at fp32, 37 MB for a voice that samples its pitch, or 40 MB for one that samples its lengths too. A release has only the fp32 files, and aula uses the fp32 weights.
- **Export:** one ONNX graph (opset 17) with tiny-voca's inputs and outputs: token ids, voice and speed in; `audio` and `durations` out. ONNX has no inverse STFT operator, so the graph does it as a transposed convolution with fixed weights, divided by the window sum.

## The heads

`aula_voice.pretrain --head` picks the head. All else stays the same.

- **convnext** (the default; runs 1 to 5): the ConvNeXt head of the table above. It must make the phase of each bin in each frame, and above about 4 kHz its harmonics are not coherent. The releases v0.1.x have it.
- **convnext-src** (run 6 and later, every release from v0.2.0; `ConvNeXtSourceHead` in `src/aula_voice/model.py`; issues [#78](https://github.com/lucasavila00/aula-voice/issues/78) and [#90](https://github.com/lucasavila00/aula-voice/issues/90)). The ConvNeXt head gets a harmonic source as input, and the phase of the source is the base of its output phase.

The parts of convnext-src:

- **The source** is a sum of harmonics at the pitch that the head gets (`harmonic_train` in `src/aula_voice/model.py`, changed from tiny-voca's pulse train). All harmonics have the same level, up to the band limit, and the top one fades in and out as the pitch moves. Harmonic k starts at the phase 2π × hash32(20261203 + k) / 2³² (`SEEDED_PHASES`; hash32 is the integer hash "lowbias32", easy to write the same in the engine; `Config.source_phase` "seeded"). So the waveform has no sharp peak in each period, as Kokoro's sine source ([issue #85](https://github.com/lucasavila00/aula-voice/issues/85)). The table is fixed and there is no noise, so the output is the same on every run.
- **Its STFT** has the window and the hop of the inverse STFT, and frame t covers the same samples.
- **The input.** For each bin, the log magnitude of the source STFT and the cosine and sine of its phase go through a linear layer into the input of the ConvNeXt blocks.
- **The output.** For each bin, a log magnitude and a phase. The output phase is the source's phase plus the trunk's phase, so each harmonic moves with F0 from frame to frame and the trunk learns only a smooth change.
- **The aperiodic part** (`--source-aperiodic`, `Config.source_aperiodic`; issue #101). A third output for each bin: the log magnitude of a noise part, added to the harmonic part before the inverse STFT. It is for breath, /s/, /t/ and the noise between harmonics, but the head almost does not use it: in v0.0.1-george it has 0.02% of the energy above 4 kHz. It starts quiet (`Config.aperiodic_bias`). The noise is a noise in time (issue #146). Sample n is hash32(`NOISE_SEED` + n), scaled to zero mean and unit variance (`time_noise`). It is a function of the sample index only, and it does not repeat for 2³² samples (49 hours). Its STFT has the frames of the source, divided by the square root of the sum of the squared window, so each bin has a mean power of 1 (`time_noise_spectrum`). The aperiodic part is exp(log magnitude) × this STFT: the noise branch of NSF and DDSP. The output then has the level that the head requests (within 0.5 dB, `tests/test_time_noise.py`). In training, the STFT for `max_frames` is a buffer that is not saved. The ONNX graph makes the same samples from the sample index, with integer arithmetic only (`export.TimeNoiseGraph`, issue #147). The releases from v0.2.12 use it (v0.2.13: arm 38 at 100,000). The checkpoints and releases before (arm 36 and earlier, v0.2.11 and earlier) used a fixed phase table, which was removed: they load, but with the noise in time, which is not the sound that they learned.
- **Noise in unvoiced highs** (`--unvoiced-noise <Hz>`, `Config.unvoiced_noise`; [issue #187](https://github.com/lucasavila00/aula-voice/issues/187)). In a frame with voicing 0, the bins above this frequency are the noise in time only. Its level is that of the harmonic and aperiodic parts together: the root of the sum of their powers. Voiced frames do not change. Without the rule, the harmonic part imitates the noise of /s/, /t/ and /f/, and they sound metallic. In training, the phase loss does not count this region, and the STFT and mel losses compare levels: the root mean square over 1 kHz and one frame (`losses.NoiseRegion`). The ONNX graph and aula's engine have the rule. The George releases from v0.0.2-george use 4,000 Hz. 0 is off: the other releases do not have it.
- **Noise in breaths** (`--breath-noise`, `Config.breath_noise`; [issue #201](https://github.com/lucasavila00/aula-voice/issues/201)). A breath has most of its energy below 4 kHz, and there the harmonic part imitates its noise: a metallic ring. With this setting, all the bins of a breath are the noise in time only, at the level of the rule above. A breath is an unvoiced frame whose energy is more than 30 dB below that of the loudest frame of the text (`BREATH_BELOW` in `src/aula_voice/model.py`). Pauses are below this limit; most consonants are above it. All other frames do not change. The rule changes no weights, so a voice needs no training for it. The George releases before v0.0.4-george and the other voices do not have it.
- **The pops** (`--pops`, `Config.pops`). Above the band limit, a voiced frame also gets a train of sharp pulses, one in each period. The source says nothing about the place of the pulses there, and the head alone makes them blurred, which is a buzz. "The rule of the pops" below has the formula.
- **The band limit** (`--harmonic-limit`, `Config.harmonic_limit`; issue #101). The highest harmonic, as a fraction of the sample rate (0.47 by default; the releases from v0.2.8 use 0.1042, 2.5 kHz). Above the limit the source has no bins, and the trunk sets the phase.
- **The soft edge** (`--source-fade <octaves>`, `Config.source_fade`; issue #138, arm 36). With a lowered limit, the source goes on above the limit for this many octaves, its level falling from 1 to 0 (a raised cosine). The input of the head sees the source up to the end of the edge; the output phase is the source's only below the limit. 0 is off.
- **The window** (`--head-fft <N>`, `Config.head_fft`; issues #90 and #122). The size and the window of the head's inverse STFT, a whole number of hops; the hop stays 300. 0 is n_fft (1,200). The releases from v0.2.7 use 600 (25 ms), so a stop and the next vowel do not share one 50 ms window. The labels and the mel targets keep n_fft.

Two training options go with it:

- **Phase loss** (`--phase-loss <weight>`, `losses.PhaseLoss`; issue #90). STFTs of the audio and of Kokoro's audio at (512, 128) and (1024, 256). Each bin becomes a unit phasor. The loss compares two phase steps: from frame to frame (the instantaneous frequency) and from bin to bin (the group delay). The distance of a pair is 1 − cos of the difference of the two steps. The weight of a pair is the square root of Kokoro's magnitude in its two bins, so silent bins do not count. The loss is not in the reconstruction gradient that sets the adversarial scale.
- **The own-pitch fine-tune** (`--stored-condition --freeze-predictors`; issue #120). The set holds Kokoro's audio made on the student's own pitch (`aula_voice.data.ownpitch`), and `condition.npy` holds that prosody. The acoustic stack and the head get it in every step. The text encoder and the predictors do not change.

**A voice learns its own rule** (`python -m aula_voice.learn_rule`, `scripts/arm81.sh`). The head makes a change of vowel ("i" to "o" in "With only") smoother than the teacher: the spectral envelope moves too little 12 to 25 times a second, and the glide sounds like a pitch corrector. A loss on the size of the movement against the teacher's audio lets the model choose the wrong movement (a wobble). So `src/aula_voice/movement.py` has a rule that gives the right one. It looks at the envelope in 36 bands. Where its fast movement in a voiced frame is smaller than `--rule` (3.5 dB for George), it makes it larger, up to 3 times and 6 dB. This training puts the effect of the rule into the weights of the head, so the released voice has no rule. The target is the voice itself with the rule: a frozen copy of the head, and the rule on its output. The student is the same head without the rule, on the same input. The loss compares, for each frame and bin, the two log magnitudes (dB) and the phase. The rule is a fixed function of the head's output, so each frame has one right answer, and the loss does not teach an average. Only the head trains: the durations, the pitch, the voicing and the acoustic stack do not change. The log gives the distance to the target (dB), and `learned`, the part of the change of the rule that the head makes (1 is all). George makes 66% of it at step 5,000. The owner compared it with the full rule (v0.0.5-george) on 13 sentences, and heard it as the same or a bit better.

The same script trains each voice. Give it the set and the released checkpoint of the voice:

```bash
bash scripts/arm81.sh data/sets/pt-br-002-kokoro-g2p runs/48-dora-pt/milestone-00010000.pt runs/82-dora-pt-learns-rule
bash scripts/arm81.sh data/sets/es-419-002-kokoro-g2p runs/49-dora-es/milestone-00010000.pt runs/83-dora-es-learns-rule
```

`scripts/envelope_movement.py` measures a voice before and after. `<checkpoint>@3.5` gives the numbers of the voice with the rule. Measure the voice first: George had 0.87 of his teacher's movement 12 to 25 times a second, but Portuguese has 0.95 and Spanish 0.96. After the training they have 1.04 and 1.03, so they move a little more than their teachers. The owner compared the new voices with the released ones on 10 sentences of each language, and chose the new ones. [docs/g2p.md](g2p.md#portuguese-v003-pt-br-is-arm-82) has their releases.

**The equalizer** (`Config.eq`, `aula_voice.release --eq <file>`; [aula#2994](https://github.com/lucasavila00/aula/issues/2994)). A voice can have a gain and a list of filters. aula's engine applies them to each sentence that it makes, so a change of the tone needs no training. It is only a setting of `config.json`. The model, the training, its losses, its measurements, the ONNX graph and the listening samples of this repository have the sound **before** the equalizer: the model learns from the teacher, and the equalizer is not an error to correct. It can hide a defect, for example a ringing on vowels, and the defect is still in the model. The flat equalizers are in `scripts/george_eq.json`, `scripts/pt_br_eq.json` and `scripts/es_419_eq.json`: each gain is 0, so the sound does not change. The `config.json` of v0.0.7-george has other values: they lower the level around 1.4 kHz.

George has no equalizer from v0.0.19-george: his `config.json` has no `eq`. `scripts/george_voiced_eq.json` is that of v0.0.17-george and v0.0.18-george. It lowers the band from 4,850 to 9,200 Hz by 6 dB, only in the voiced frames.

| Key | What it is |
| --- | --- |
| `gain` | The gain of the full sound, in decibels |
| `filters` | The filters of the full sound, in their order |
| `voiced_filters` | The filters of the voiced frames, in their order. A ramp of 30 ms mixes them in and out at each edge of the voiced frames. A voice with no such key has none |
| `type` | `highpass`, `lowshelf`, `peaking`, `highshelf` or `lowpass`: the filters of the Audio EQ Cookbook, as in Web Audio |
| `hz` | The frequency |
| `q` | The width of `peaking`, or the resonance of `highpass` and `lowpass`. It is linear: 0.7 is a Butterworth filter. A shelf has none |
| `db` | The gain of `peaking` and of the shelves, in decibels |

**The rule of the pops** (`Config.pops`, `ConvNeXtSourceHead.spectrum`). The tensors are `head.pop_out.weight` [2 x bins, 256] and `head.pop_out.bias`. Its input is the input of `head.out`.

1. *The train.* It is made as the harmonic source (`harmonic_train`), from the same phase `theta` of the fundamental. The limit is 0.47 of the sample rate, with no soft edge. For each sample, with `H = max(1, 0.47 x rate / F0)`:

   `p = sqrt(2 / H) x sum over k of clamp(H - (k - 1), 0, 1) x cos(k x (theta + 1.5))`

   So the pulse is at `theta` = -1.5. At the lowest F0 (50 Hz), `k` goes up to 226 at 24 kHz and to 452 at 48 kHz.
2. *Its STFT*, `P`, with the window and the frames of the source, divided by the square root of the sum of the squared window: 15 at 24 kHz, 21.2132 at 48 kHz.
3. *The mix.* `pop_out` gives for each bin `a` (the first half) and `b` (the second half). `share = sigmoid(a)`. `m` is the log magnitude of the harmonic part, with the levels of the highs and the clamp, and `X` is that part, with its phase:

   `X' = sqrt(1 - share) x X + sqrt(share) x exp(m) x e^(i b) x P`

   This is only for the bins above the band limit (from bin 65, at both rates) of a frame with voicing 1. All other bins keep `X`.
4. The aperiodic part and the rules of the noise come after it, with no change. The level in the rule of the unvoiced highs is still from `m`.

**The ONNX export of convnext-src** (`SourceGraph` in `src/aula_voice/export.py`). The graph computes the source from its inputs: the pitch curve and the running phase of the fundamental in float64 (CumSum), 226 harmonics (enough for 50 Hz) with the 226 start phases as stored numbers, the STFT as a matrix product with a DFT basis from its formula (in float64), and the features. A harmonic above the band limit gets the weight 0, so the sum is that of `harmonic_train`. The graph uses opset 17 and only these ops: Add, Cast, Clip, Concat, Constant, ConstantOfShape, Conv, Cos, CumSum, Div, Equal, Erf, Exp, Expand, Floor, Gather, GatherElements, Greater, LayerNormalization, Log, MatMul, Mod, Mul, Neg, Pad, Range, Reciprocal, Reshape, Round, ScatterElements, ScatterND, Shape, Sin, Slice, Softmax, Split, Sqrt, Squeeze, Sub, Transpose, Unsqueeze, Where. `Config.unvoiced_noise` adds Less, `Config.breath_noise` adds And and ReduceMax. `Config.prosody` "flow" adds Gemm, Identity, Not and Sigmoid. CumSum, Log, Exp, Clip, Floor, MatMul and the arithmetic also run on float64.

This head is much more sensitive to rounding than the ConvNeXt head. Its input features (the cosine and sine of the source phase) and its output phase follow the running phase of the source. A small change of F0 adds up over the utterance, and the trunk then makes a different output. In PyTorch, a pitch change of 1e-4 in log F0 (0.17 cents) changes the log mel of the output by 0.05 (L1). So:

- The fp32 graph gives 54 to 75 dB against PyTorch on validation clips (the ConvNeXt head: about 110 dB). The same PyTorch model gives 59 to 76 dB between the CPU and CUDA. The export check of training accepts 50 dB for this head (`EXPORT_MIN_SNR_DB_SOURCE`).
- The fp16 graph of `to_fp16` keeps the source in float32, but its prosody and trunk in fp16 change the output by a log mel L1 of about 0.1. The fp16 graph is not a copy of the model for this head.


`scripts/band_periodicity.py` measures how periodic the audio is in each band (0–1, 1–2, 2–4 and 4–8 kHz). On the 426 validation clips of `full-011-kokoro-f0-phonevoice`, Kokoro is 0.299 at 4–8 kHz, and audio with random phase in each frame is 0.277.

## The pitch labels

Runs 0 to 3 learn pitch and voicing from a pitch tracker (pYIN or RMVPE) on Kokoro's audio. Training corrects the tracker's errors in three ways: an outlier test with interpolation (`continuous_pitch`), a weight of 0.1 on the voiced frames that fail the test, and the rule "a vowel is voiced".

Run 4 ([issue #63](https://github.com/lucasavila00/aula-voice/issues/63)) learns them from Kokoro's own F0 curve. This curve is an extra output of the pinned Kokoro graph (`src/aula_voice/data/kokoro.py`). The weights do not change, and the audio stays the same bytes. The curve has one value for each 300 samples, so it is on the student's frames. A frame is voiced when its F0 is above 10 Hz, the threshold of Kokoro's sine source. With this threshold, only pauses are unvoiced: Kokoro keeps its sine source on in unvoiced consonants, and its decoder makes them noisy. Such a set has `pitch_tracker` `kokoro` in its manifest. Train on it with `aula_voice.pretrain --pitch-labels kokoro`. That option has none of the three corrections. Every voiced frame counts fully, at its own value. The unvoiced frames (the pauses) keep the interpolated fill at a weight of 0.1, as in all runs. The model has no vowel rule (`Config.voiced_vowels` is off), so its release `config.json` has an empty `vowel_ids`.

Run 5 ([issue #69](https://github.com/lucasavila00/aula-voice/issues/69)) keeps Kokoro's pitch, but its voicing comes from the phonemes (`src/aula_voice/data/phonevoice.py`). Kokoro's duration windows are one token late: the window of token i holds the sound of token i + 1 ([issue #70](https://github.com/lucasavila00/aula-voice/issues/70)). A frame is voiced when the sound in its window is a voiced phoneme (a pause takes the nearest sound, a stress mark the next one, a length mark the one before), its log RMS energy is at least -5.5, and Kokoro's F0 is above 10 Hz. Unvoiced consonants are then unvoiced, and vowels stay voiced. Make the set from a Kokoro-F0 set with `python -m aula_voice.data phonevoice`, and train on it with `--pitch-labels kokoro`, as run 4.

## The duration labels

Kokoro's durations are one token late against its audio: the window of token i holds the sound of token i + 1 ([issue #70](https://github.com/lucasavila00/aula-voice/issues/70)). Runs 0 to 5 learned them as they are. So the student's durations were late too: each word started and ended about 45 ms late, and the window of the last phoneme of each call held the pause after it (about 0.7 s, [aula#531](https://github.com/lucasavila00/aula/issues/531)). aula corrected the word times with a one-token shift ([aula#530](https://github.com/lucasavila00/aula/pull/530)).

The set `full-012-kokoro-f0-phonevoice-durfix` ([issue #81](https://github.com/lucasavila00/aula-voice/issues/81)) has corrected durations (`src/aula_voice/data/durfix.py`). Only the durations change; the audio, the ids, the pitch and the voicing are the same bytes, and the sum of the durations is the same. For the padded ids `[pad, t1, ..., tn, pad]`:

- The start pad gets Kokoro's start pad less 4 frames, and t1 gets those 4 frames: the first sound starts a median of 3.5 frames before Kokoro's start pad ends.
- Each token tk (k from 2 to n) gets the window of the token before it. A mark or a space inside a clip thus gets the window that holds its pause.
- The tokens after the last token with a sound (the final mark) keep 4 frames: the decay of the last sound. The end pad gets the rest of the pause. With no final mark, the last phoneme keeps the 4 frames. Every token keeps at least 1 frame.

The two constants come from the MMS_FA forced aligner and the sound edges on the 200 clips of issue #70 (`scripts/durfix_check.py labels --sweep` and `scripts/word_lag.py`; they were one-off checks and are in main `c3f3357`). With the new labels and no shift, the word errors against the aligner have medians of -2 ms (start) and +6 ms (end); the first word's start is -6 ms, and the last word's end is +6 ms. The end of the last real token (where aula cuts the audio) is a median of 8 ms before the end of the sound (the last frame no more than 40 dB below the loudest frame), with 90% of the clips within 48 ms. With Kokoro's durations, that cut is 688 ms after the end of the sound.

The voicing of run 5 (`phonevoice.py`) reads Kokoro's windows one token late (offset 1). On the corrected windows, offset 0 gives the same labels on all 7,239,816 frames of the set. So the new set keeps the voicing bytes, and its manifest says offset 0.

`Config.duration_labels` is "own-sound" for a model trained on such a set (`pretrain.py` reads it from the set, and `Clips` refuses a set of the other kind). It is in the model's `config.json`. A tool that gives the student Kokoro's durations (the pitch stress test, `scripts/listen_step.py`) corrects them first. Make the set with `python -m aula_voice.data durfix`.

The smoke run (run 5's recipe on the new set, 10,000 steps on the RTX 2070, issue #81) learned these durations. With its own durations, its own audio and no shift, the word errors have medians of -2 ms (start) and +5 ms (end), the first word -8 ms and the last word +2 ms, and its last real token ends a median of 15 ms before the end of its sound. A control run on the old set (the same seed and settings) has the same mel and STFT within 2.2% from 2k to 8k steps.

## Expected quality

- Clearly better than tiny-voca: the right accent and timbre, sound up to 12 kHz, no buzz.
- A bit below Kokoro: softer fast moves in pitch and in the high band (see "Fast moves are averaged").
- The largest risk is a metallic sound from adversarial training of a small head. The plan ([issue #1](https://github.com/lucasavila00/aula-voice/issues/1)) has a fallback.

## Fast moves are averaged

A loss on each frame (L1 on log F0, or an STFT loss with long windows) gives the lowest error to the average of the moves that can happen at that time. When the model is not sure where a fast move lands, it makes a slow, early ramp. This is the main defect of the student. It is small on a Kokoro teacher, and clear on George (a low male voice with fast, sharp moves). The numbers are from arm 37 (George, 70k steps), on 490 validation clips, with the teacher's durations.

| Where | Teacher | Student | Cause |
| --- | --- | --- | --- |
| Pitch at a phrase end: the steepest step | 4.5 st a frame (`.`), 3.6 (`?`) | 1.7, 1.6 | The fall or rise starts 30 to 56 ms early and is a glide. A question ends as a statement. |
| Pitch inside a phrase | 2.3 st a frame | 1.75 | On time |
| High band (3 to 8 kHz) at the end of a voiced sound: 90% to 10% fall | 15 ms | 23.5 ms | No loss or critic sees less than 21 ms (STFT 512) |
| Frames with the high band 6 dB or more over the teacher | | 10% (Emma: 0 to 1%) | The same |

What is not the cause:
- **The size of the prosody stack** (0.8M). The pitch spread matches the teacher at each time scale (0.99), and the error is the same in the training clips at the 25 to 100 ms scale.
- **The pitch labels.** RMVPE is 0.12 st from crepe on periodic frames, and the error is the same on clean and weak frames.
- **Creak.** The teacher's pitch detail under 25 ms does not fix the sound. Its detail under 100 ms does.
- **Durations.** The predicted durations are 0.91 to 0.99 of the labels, and the fricative bursts have the teacher's length.

Loss terms that see short times fix part of it: `--short-windows` (STFT 128 and 256, a phase term and a critic at 256) takes the high-band fall from 23.5 to 21 ms. For the pitch, `--prosody-critic W` adds a critic of the pitch contour ([issue #143](https://github.com/lucasavila00/aula-voice/issues/143)). It reads the log pitch on the voiced frames and the voicing, with the frame states of the text as its condition, and adds adversarial and feature-matching terms on the predicted pitch at weight W. The training texts must also hold questions, exclamations and short replies ([issue #183](https://github.com/lucasavila00/aula-voice/issues/183)).

Arm 39 (`scripts/arm39.sh`) is a fine-tune of arm 37 at 70k on full-015-george, with `--short-windows` and `--prosody-critic 1`. At 15k steps it makes the falls steeper. The release [v0.0.1-george](https://github.com/lucasavila00/aula-voice/releases/tag/v0.0.1-george) is arm 39 at step 200,000. "The George recipe" below gives the steps.

`scripts/pitch_kinds.py` gives, for each kind of phrase end, the step, the peak, the pitch at the teacher's last voiced frame ("at cut", semitones), the place of the voicing cut (where the voicing probability falls through 0.5, against the teacher's edge) and the width of its fade (0.9 to 0.1). On the 579 validation clips of full-015-george, with the teacher's durations:

| End | Step T / arm 37 / arm 39 | Peak ms, arm 37 / 39 | At cut st, arm 37 / 39 | Cut ms, arm 37 / 39 | Fade ms, arm 37 / 39 |
| --- | --- | --- | --- | --- | --- |
| Statement | 4.47 / 1.71 / 3.72 | -33 / 10 | -2.8 / -1.0 | -12 / -11 | 92 / 103 |
| Question | 3.16 / 1.86 / 3.29 | -51 / -22 | -3.4 / -2.0 | -22 / -23 | 76 / 92 |
| Short reply | 2.77 / 1.89 / 3.02 | -54 / -41 | -3.7 / -2.7 | -18 / -48 | 81 / 95 |

The critic makes the steps as steep as the teacher's. It does not move the build-up on single words: on "What?" the peak stays at 0.350 s (the teacher: 0.412 s), and the pitch at the teacher's voicing end goes from 114 to 80 Hz (the teacher: 183 Hz). On "arm!" the peak stays near 1.40 s (the teacher: 1.48 s). The teacher's voicing stops in one frame; the student's probability fades over about 100 ms.

Kokoro's PL-BERT as a text context encoder, in a fine-tune of arm 39 with the acoustic stack frozen, did not make the phrase ends better at 10k steps. "The predictor that samples" below is the generative one.

## The predictor that samples

`prosody_head` gives the average of the ways to say a text. `Config.prosody` "flow" puts a small generative network in its place (`ProsodyFlow` in `src/aula_voice/flow.py`; [issue #184](https://github.com/lucasavila00/aula-voice/issues/184)). It learns the way from noise to one recorded contour (flow matching), so its output is one of the ways. The default is "average". The releases of George from v0.0.8-george have "flow".

| Part | Choice |
| --- | --- |
| Input | The states of the prosody stack |
| Output | Log F0, voicing and energy of the whole text, and the levels of the highs of a voice that has them ("The levels of the highs" below) |
| Network | 4 transformer blocks with 128 channels, 0.77M parameters. The time of the flow sets a scale and a shift in each block |
| Pitch and energy | Scaled to zero mean and unit variance. The pitch of an unvoiced part is a straight line between its neighbours |
| Voicing | -1 or 1 in training. The output is voiced above 0 |
| Sampling | 8 steps of DPM-Solver++ (2M), closer together at the start and at the end (`grid`). Each step calls the network once, and combines its last two answers |
| Noise | A hash of the tokens (`text_key`), so the same text gives the same audio on every run. One noise for all texts moves the start of each sentence in the same direction, by up to 2.4 semitones |

**The export.** The ONNX graph has the 8 steps one after the other. It makes the noise from its input `input_ids` (`flow_noise_graph` in `src/aula_voice/export.py`), so a voice that samples has the inputs of each other voice. aula's engine makes the noise from the token ids too. The noise needs only `hash32`, and a logarithm, a cosine and a square root in float64, so each engine has the same numbers. In `aula-voice.avw` the network is f16: with int8, the pitch is 13 cents too low.

`python -m aula_voice.learn_flow` trains it, and all the other weights stay as they are. Arm 84 is George. Its 60,000 steps take about 80 minutes on an RTX 2070:

```bash
bash scripts/arm84.sh data/sets/full-016-george-g2p runs/81-george-learns-rule/milestone-00005000.pt runs/84-george-flow
```

The numbers are from the validation clips, with the teacher's durations and one noise. A sample does not have to be the contour of the recording, so its pitch error is not a defect.

| Measure | Teacher | Arm 81 (average) | Arm 84 |
| --- | --- | --- | --- |
| Pitch detail under 38 ms, against the teacher | 1 | 0.88 | 0.82 |
| Pitch detail under 212 ms, against the teacher | 1 | 0.96 | 1.00 |
| Mean largest step at a statement end, semitones a frame | 4.46 | 3.10 | 3.45 |
| Peak at a statement end, against the teacher | 0 | -19 ms | -5 ms |
| Peak at a question end, against the teacher | 0 | -28 ms | 4 ms |
| Pitch jumps a minute | 4.8 | 3.3 | 3.9 |
| Range of the pitch in a phrase, against the teacher | 1 | 1.00 | 0.99 |
| Questions that do not fall at the end | 21% | 11% | 22% |

Arm 84 ends as many questions high as the teacher, but often not the same ones: the level at the end of a question has a correlation of 0.31 with the teacher's, with the solver above. The teacher lets 65% of his yes/no questions fall in the training clips, so the network learns that they mostly fall.

**Portuguese and Spanish.** Arm 87 (Portuguese) and arm 88 (Spanish) have the same training as arm 84:

```bash
bash scripts/arm84.sh data/sets/pt-br-002-kokoro-g2p runs/82-dora-pt-learns-rule/milestone-00005000.pt runs/87-dora-pt-flow
bash scripts/arm84.sh data/sets/es-419-002-kokoro-g2p runs/83-dora-es-learns-rule/milestone-00005000.pt runs/88-dora-es-flow
```

Their teacher, Kokoro, says a text in the same way each time. The average of one way is that way, so arms 82 and 83 are already near the teacher, and the gain is smaller than George's. The numbers of arms 87 and 88 are the mean of 8 noises:

| Measure | Teacher, Portuguese | Arm 82 (average) | Arm 87 | Teacher, Spanish | Arm 83 (average) | Arm 88 |
| --- | --- | --- | --- | --- | --- | --- |
| Pitch error, semitones | 0 | 0.90 | 0.80 | 0 | 0.61 | 0.65 |
| Pitch detail under 38 ms, against the teacher | 1 | 0.93 | 0.95 | 1 | 0.91 | 0.95 |
| Pitch detail under 212 ms, against the teacher | 1 | 1.02 | 0.99 | 1 | 0.92 | 0.99 |
| Mean largest step at a statement end, semitones a frame | 10.07 | 7.76 | 7.88 | 9.27 | 8.55 | 7.52 |
| Mean largest step at a question end, semitones a frame | 6.91 | 4.56 | 5.79 | 5.57 | 4.36 | 4.49 |
| Peak at a statement end, against the teacher | 0 | -3 ms | -1 ms | 0 | -9 ms | 0 ms |
| Peak at a question end, against the teacher | 0 | 13 ms | 5 ms | 0 | -8 ms | -4 ms |
| Pitch jumps a minute | 4.8 | 1.8 | 3.5 | 4.8 | 2.9 | 4.0 |
| Flicker of the voicing a minute | 3.6 | 3.2 | 4.3 | 3.0 | 2.3 | 3.1 |
| Range of the pitch in a phrase, against the teacher | 1 | 1.02 | 0.99 | 1 | 1.03 | 1.00 |
| Questions that do not fall at the end | 21% | 21% | 24% | 19% | 25% | 23% |
| Level at the end of a question, correlation with the teacher (one noise) | 1 | 0.87 | 0.74 | 1 | 0.97 | 0.95 |

### The levels of the highs

The teacher's vowels have dark and bright spots above 5 kHz, and they differ from take to take. A sound part that does not know them learns their average: an even haze, which sounds like a buzz. With `Config.high_levels`, the network of the pitch also samples these levels, and the head gets them as an input (`src/aula_voice/levels.py`; [issue #238](https://github.com/lucasavila00/aula-voice/issues/238)). George has them. Portuguese and Spanish do not.

| Part | Choice |
| --- | --- |
| The levels | 35 numbers for each frame: the log power of bands of 200 Hz from 5 to 12 kHz, scaled to a mean near 0 and a spread near 1. They use the window of the head |
| An unvoiced frame | All its levels are 0 |
| Noise | That of the text with another start number (`LEVEL_SEED`), so the levels do not change the noise of the pitch |
| Loss | The 35 levels together count as one of the other curves |
| Into the head | `level_in` adds them to the input of the ConvNeXt blocks. `level_out` adds them to the log magnitude of the harmonic part. Both are linear, with no bias, and start at 0 |
| Size | About 29,000 parameters |

In training, the sound part gets the levels of the recording. The network of the pitch learns them in a run of its own, `python -m aula_voice.learn_flow --levels`. That run starts from a voice that samples its pitch: the new weights start at 0, so the pitch is the same at the start.

These are 48 validation clips: the vowels from 6.2 to 9.4 kHz. In the first three rows a voice has the pitch, the rhythm and the levels of the teacher. In the last row it has its own.

| Measure | Teacher | v0.0.13-george (no levels) | v0.0.14-george and v0.0.15-george | v0.0.16-george |
| --- | --- | --- | --- | --- |
| Match with the dark and bright spots of the teacher (correlation) | 1 | 0.77 | 0.965 | 0.971 |
| Average error of the level | 0 | 3.9 dB | 1.50 dB | 1.29 dB |
| Average level of the quietest fifth, against the teacher | 0 | not measured | +0.43 dB | +0.60 dB |
| Spread of the spots | 6.4 dB | 5.7 dB | 5.6 dB | not measured |

### The holes of the highs

Between the bright spots of the teacher's vowels there are dark ones, the holes. Nothing tells the sound part where each hole is, so a loss that compares point by point gives it a safe answer: the average, an even haze. George has two trainings that make his holes as deep as the teacher's. The first one is for the network of the pitch and of the levels, and the second one is for the sound part.

**The network of the pitch** (`python -m aula_voice.learn_curves`). The loss of the flow sees one call of the network at a time. Here the solver runs as in speech, with all its calls, and the losses compare the curves that come out. The movement of the levels goes to that of the teacher. The pitch, the voicing, the energy and the level of each sentence stay.

**The sound part** (`python -m aula_voice.pretrain --sound-part --own-curves <file>`). In speech, the sound part gets the curves of George and not those of a recording. So each step has a second pass on his own curves, which `python -m aula_voice.own_curves` makes for 2,400 clips. `src/aula_voice/holes.py` has the losses. They are the same in both passes, and none of them says where a hole is:

| Loss | What it does | Weight |
| --- | --- | --- |
| A critic that hears only the holes, from 4 to 12 kHz | It tells the holes of the recording from those of the voice | 0.3 of the push of the mel loss |
| The mean depth of the holes, from 5 to 9 kHz | It goes to that of the recording | 20 |
| The power of each 1,000 Hz over 0.11 s | It goes to its goal, so a deeper hole does not make the sound louder or quieter | 20 |
| The mean power of each 1,000 Hz | It goes to its goal | 4 |

- **The goal of the power** is that of the recording. In the second pass it is the power that George's own levels ask for, from 5 kHz.
- **The first pass** also has the mel loss and the critics of Vocos and BigVGAN, as in "The sound part" below.
- **The second pass** has no loss that compares point by point, because the recording has other curves. The critics of Vocos and BigVGAN give only their score there.
- **The voice of a milestone** is the running mean of the weights over about 50 steps. A single step moves the levels up and down.

60 test sentences that the voice says with its own lengths, pitch and levels:

| | Teacher | v0.0.20-george | v0.0.21-george |
| --- | ---: | ---: | ---: |
| Depth of the holes in the voiced sounds, 5 to 7 kHz | 7.79 dB | 7.25 dB | 7.82 dB |
| The same, 7 to 9 kHz | 7.23 dB | 6.80 dB | 7.26 dB |
| Level of S, 5 to 12 kHz | 21.31 dB | 20.41 dB | 21.36 dB |
| Level of T, 5 to 12 kHz | 14.43 dB | 13.40 dB | 14.26 dB |

The highs in the vowels are not quieter than in v0.0.20-george: only the holes are deeper. The slow movement of the highs, over 0.12 s, is still a little weaker than the teacher's.

### The lengths

The duration predictor also gives an average, so George's vowels differ less in length than the teacher's. `Config.durations` "flow" puts a network of the same kind in its place (`DurationFlow`; [issue #224](https://github.com/lucasavila00/aula-voice/issues/224)). It uses the blocks and the solver of the network above, on tokens and not on frames.

| Part | Choice |
| --- | --- |
| Input | The states of the text encoder |
| Output | log(1 + frames) of each token of the text: sounds, stress marks, pauses and the two ends |
| Whole frames | The training adds a random part of -0.5 to 0.5 of a frame to each label. The voice rounds the output, and a token has at least 1 frame |
| Noise | That of the pitch, with another start number (`DURATION_SEED`) |
| Speed | It divides the sampled lengths |

Only the new network trains. The pitch then follows the sampled lengths. Arm 89 is George: 20,000 steps, about 30 minutes on an RTX 2070. The validation loss is the lowest at step 10,000, and `best.pt` has that step:

```bash
bash scripts/arm89.sh data/sets/full-016-george-g2p runs/84-george-flow/milestone-00060000.pt runs/89-george-durations
```

These are the validation clips, with 8 samples of each text:

| Measure | Teacher | Arm 84 (average) | Arm 89 |
| --- | --- | --- | --- |
| Spread of the vowel lengths, against the teacher | 1 | 0.88 | 1.03 |
| The same, inside a clip | 1 | 0.89 | 1.03 |
| Frames for each phoneme, against arm 84 | 1.03 | 1 | 1.03 |
| Vowels of more than 15 frames | 0.50% | 0.09% | 0.51% |
| Consonants of 1 frame | 4.8% | 2.0% | 5.4% |
| Pause at a comma, frames: mean and spread | 21.6, 11.8 | 20.8, 8.8 | 23.0, 12.3 |

The ONNX graph and aula's engine make the noise from the token ids, as for the pitch. The release from v0.0.9-george has this network.

Arm 90 (Portuguese) and arm 91 (Spanish) have the same training. Their validation loss is the lowest at the last step, 20,000:

```bash
bash scripts/arm89.sh data/sets/pt-br-002-kokoro-g2p runs/87-dora-pt-flow/milestone-00060000.pt runs/90-dora-pt-durations
bash scripts/arm89.sh data/sets/es-419-002-kokoro-g2p runs/88-dora-es-flow/milestone-00060000.pt runs/91-dora-es-durations
```

Kokoro has one timing for a text, so the average is already near it, and the gain is smaller than George's. A nasal vowel and its tilde count as one sound:

| Measure | Teacher, Portuguese | Arm 87 (average) | Arm 90 | Teacher, Spanish | Arm 88 (average) | Arm 91 |
| --- | --- | --- | --- | --- | --- | --- |
| Spread of the vowel lengths, against the teacher | 1 | 0.96 | 1.02 | 1 | 0.94 | 1.03 |
| The same, inside a clip | 1 | 0.96 | 1.02 | 1 | 0.95 | 1.03 |
| Frames for each phoneme, against the average | 1.02 | 1 | 1.02 | 1.02 | 1 | 1.02 |
| Vowels of 1 frame | 0.02% | 0.00% | 0.43% | 0.01% | 0.01% | 0.46% |
| Consonants of 1 frame | 0.04% | 0.03% | 0.41% | 0.01% | 0.01% | 0.41% |
| Pause at a comma, frames: mean and spread | 7.9, 5.7 | 8.0, 5.4 | 8.2, 6.0 | 11.5, 6.7 | 11.5, 6.4 | 12.0, 7.0 |

### The hyphen

The English G2P gives `-` between two words that the text joins with a hyphen ([docs/g2p.md](g2p.md#the-phonemes-of-english)). `python -m aula_voice.learn_symbol` teaches it to a voice that samples its pitch and its lengths ([issue #239](https://github.com/lucasavila00/aula-voice/issues/239)). It has the token id 26, which Kokoro's table leaves free.

- The token starts as a copy of the space. Only its row in the token table, the network of the pitch and the network of the lengths train.
- The set is the set of the voice with the hyphen in its phonemes (`scripts/george_hyphen.py`): 818 training clips have one. The audio, the pitch and the lengths are the same files.
- Each step has 4 clips with a hyphen. The states of the other clips do not change, so they are in the memory.

```bash
.venv/bin/python scripts/george_hyphen.py data/sets/full-016-george-g2p <g2p.safetensors> data/sets/full-140-george-hyphen
.venv/bin/python -m aula_voice.learn_symbol --data data/sets/full-140-george-hyphen --init-from <checkpoint> --out <run folder>
```

10,000 steps take about 35 minutes on an RTX 2070. `scripts/hyphen_pitch.py` gives the top of the pitch of a word against that of the word before it, in semitones, on the 21 validation clips with a hyphen (words of four letters or more, 8 samples):

| Between the words | Pairs | Teacher | v0.0.14-george | v0.0.15-george | v0.0.15-george with a space for the hyphen |
| --- | ---: | ---: | ---: | ---: | ---: |
| A hyphen | 17 | -5.1 | -4.3 | -5.0 | -4.3 |
| A space | 128 | -1.7 | -1.8 | -1.7 | -1.7 |

The validation loss of the lengths is 1% worse than in v0.0.14-george (0.354 against 0.350). That of the pitch is a little better (0.242 against 0.246).

### The text part of the reading

With `Config.reading_encoder`, the networks of the lengths and of the pitch read the text with their own copy of the token table, the text encoder and `prosody_stack`. The sound part keeps the states that it knows, so it does not change. v0.0.18-george has this copy.

- `python -m aula_voice.learn_reading` starts the copy from the text part of a voice. The copy and both networks then train together: one pass of the encoder gets the loss of the lengths and the loss of the pitch. The copy has a smaller learning rate than the networks.
- The embedding of the voice and the place of a frame in its token are the same for both parts. They do not train.
- The noise of a text is the same as without the copy.
- The copy has 2.4 million parameters.

### The meaning of the words

With `Config.text_states`, the token table of this part also gets what a language model knows of the word of each token. One linear layer, which starts at 0, adds it. v0.0.18-george has the language model ELECTRA-small of Google (Apache-2.0, 13.5 million parameters). It is a ready-made model and does not train here.

1. The language model reads the whole text, with the words that the G2P reads ("84" is "eighty four").
2. The states of a piece of a word are the outputs of its blocks 6 and 12, side by side: 512 numbers.
3. The slots of the G2P say which word of the text each phoneme comes from. Each token of a word gets the mean of the pieces of its word. A mark and a hyphen get those of their own piece. A space and the two ends get 0. The voice has no token for "¿" and "¡", so they do not count as a part of the word after them.
4. Each number is scaled to the mean 0 and the standard deviation 1 of the training set.

| Step | Code |
| --- | --- |
| The states of the clips of a set | `python -m aula_voice.meaning` |
| The training with these states | `python -m aula_voice.learn_reading --text-states` |
| The language model in the release files | `python -m aula_voice.release --text-model <model folder> <scale.pt>` (`src/aula_voice/text_model.py`) |

`model.safetensors` has the language model as `text_model.*`, and the list of its pieces in its metadata (`vocabulary`). `model.onnx` has three more inputs: the pieces, the word of each piece, and the word of each token.

`python -m aula_voice.g2p.states` makes the states of the G2P in place of those of a language model. No voice has them.

### The sentence patterns

The set of George has almost no sentence with a tag at its end ("..., you know."), a name, an aside or a speaker inside a quote. So George says a tag slowly and almost at his level, and more training on the same set does not help. `full-148-patterns-all` adds 5,653 training recordings of these sentences by the same teacher, with the same settings and checks ([texts/patterns.jsonl](../texts/patterns.jsonl): 6,000 texts).

| Step | Script |
| --- | --- |
| Count the patterns of a set or of a list | `scripts/text_patterns.py` |
| Find sentences with the patterns in public-domain books | `scripts/pattern_candidates.py` |
| Choose the texts, more for the larger gaps | `scripts/pattern_texts.py` |
| Record, check and join them to the set of today | `scripts/george_patterns.sh` |

```bash
bash scripts/george_patterns.sh runs/148-patterns data/ming <aula clone> data/george/full-140-george-hyphen data/george/<new set>
```

- **The texts.** 5,516 are sentences of Project Gutenberg books (public domain). 484 are written for this repository ([texts/patterns.txt](../texts/patterns.txt)).
- **Several texts at one time.** `ming.py --batch 25` is about 8 times as fast as one text at a time on an RTX 2070. Each clip has its own noise, so it is the same recording but for the rounding: of 50 clips, 47 had the same length, and the largest difference was 0.1 s.
- **The sound of a tag.** A tag must be low and not slow against the rest of its sentence. A recording whose tag is more than 1 semitone over the sentence, or more than 2 times as slow, is left out. The limits are the same for all tags (`TAG` in `scripts/patterns_set.py`).
- **A second validation split.** The split `patterns` has new recordings that no training reads. The split `validation` does not change. `Clips(<set>, "patterns", ...)` reads it.

### Alignment

After the pretraining, a voice can say a sentence in many ways. The alignment teaches it which of its own ways to prefer. This is what language models call alignment: from what the model can do to what we prefer. There is no reward model: the target is a chosen take.

The teacher was recorded with a new start for each text, so his pitch, range, speed and loudness change from text to text by chance. The pretraining teaches this chance too, and the voice draws it again for each sentence. A lesson then sounds like many takes. `python -m aula_voice.align` makes 16 takes of each text, chooses one, moves it to fixed levels, and teaches it to the two networks that sample. Its last run also learns the melodies of new recordings of the teacher.

| Part | Choice |
| --- | --- |
| Texts | The sentences of the text lists, as aula speaks them. With `--paragraphs`, also texts of more than one sentence, whole. 500 of each are held out |
| Lengths | The average of the 16 samples, `pace` times as fast. A recording has its own lengths |
| Target | The liveliest take: its pitch, its voicing and its energy |
| Levels of the highs | They stay sampled. The new network gives the levels that the pretrained one gives from the same noise, when its pitch is held at the take |
| Points of the training | The 8 times of the solver |
| What trains | `duration_flow` and `prosody_flow`, and in the last run `prosody_flow` alone. They keep their form, so aula's engine needs no change |

#### The target

**One take, and no average.** An average of takes moves less than each of them: a voice that learns it is even and calm. So the target is one real take, the liveliest (`liveliest`). Four numbers say how lively a take is: the movement of the pitch inside the words, the speed of the pitch, the strength of the stress, and the range. The end of a take must move to its level, and a large move against the start sounds wrong. So a take with a move of more than 3 semitones there is not chosen, or it is in the nearer half when most takes have one.

**The same levels.** Two texts can have different levels, and then a paragraph sounds like takes of different days. So each sentence of a kind gets one level at its start and one at its end, for three things:

| | The same in each sentence of a kind |
| --- | --- |
| Pitch | The mean before the last 0.5 s of voice, and the mean of the last 0.5 s |
| Loudness | The same two means, without what the sounds of the text give |
| Brightness | The same two means for each of the 43 levels of the highs, over the loudness, without what the sounds of the text give |

- **One function** (`even`) makes all three moves. The move is one number for the start and another for the end. Between them it is a smooth curve over the 0.5 s of voice before the end, so the melody stays.
- **The kinds** are the statement, the exclamation, the question that rises and the question that falls. The end of a question that rises is its rise, so its pitch moves with the start.
- **The level of a kind** is the median of its sentences of 8 to 22 words. So a short sentence and a long one have the same level.
- **The sounds of the text** (`normal_of_tokens`). An "s" is brighter than an "m", and that is no fault of a take. The mean of each token over many sentences is taken out before the measure.
- **The movement of the highs stays.** They are still samples. Only the two means of a sentence move (`even_levels`), so no haze comes. The levels of a text can move only after the last call of the solver. The solver is linear, so a call at the time t moves by t of it.
- **The lowest pitch.** The end of a sentence is near the lowest pitch of the voice. A take that moves down comes near to it with no corner.
- **A paragraph.** Each sentence gets the levels that it has alone. The move goes from one sentence to the next one in the pause between them (`evener`).

**The levels of an energetic take.** The pitch, the brightness and the pace are not the normal ones of the voice. They are what 1 of 10 of its takes reaches, against the mean take of the same text. The code measures them from the takes (`choose`, `energy_of`), so they are not numbers of one voice. For George they are 0.92 semitones, 1.19 dB and 4.6% faster.

#### The recordings of the teacher

The takes of a voice have a melody from word to word that is not as good as that of its teacher. They also stop where a word ends in a vowel and the next one starts with a vowel ("the object"). So the last run (`--recordings`) has new recordings of the teacher.

- **Half of the time, the teacher** (`taught`). The target is the liveliest recording of the text that is smooth and is not a bad one.
- **Half of the time, the voice** (`beside`). The target is the liveliest of its 16 takes that is smooth. A quarter of this half is paragraphs. The recordings alone are slower in their pitch than an energetic take, and a voice that learns only from them gets calmer.
- **Smooth** (`links.smooth`). Between the two vowels, the voicing does not stop and the loudness has no dip of more than 6 dB. The rule reads the curves, so it is the same for both halves. A text with no smooth take is left out.
- **A bad recording** (`usual`) is compared with the middle one of its text. It is refused when it is more than 6% longer, 1 dB quieter or 1.5 dB duller (3.8 to 6.5 kHz against the lows), or when 10% more of its sounds are not those of the text.
- **The end of a sentence** has its exact level, as far from the start as in the recordings (`taught`). With the distance of the voice's own takes, the move to the level bends the melody.
- **The same labels as the pretraining.** The borders and the voicing of the recordings come from the program that made the set of the pretrained voice, with the rules of that set (`aula_voice.data.recordings`, `--set`). A trial voice also learned the lengths of recordings with a newer rule for the end of a hiss. Its "s" and "f" were 77 ms long and not 106 ms, and Whisper heard 60 wrong words and not 38.
- **The lengths do not train.** The voice keeps those of run 2.

**The step that is kept** (`best_step`). More steps make the melody worse. So each check measures how far the melody of the voice is from that of the teacher, on 120 recorded texts that no training reads (`melody.excess`): the mean pitch of each word, against each recording of the text, less the distance between two takes of one speaker. 0 is a voice that chooses its melodies as the teacher does. `best.pt` is the step with the lowest number, of those whose level of a sentence changes at most 25% more from noise to noise than at the start.

#### The three runs

| Run | Options | It starts from | Its targets |
| --- | --- | --- | --- |
| 1 | `--level 0` | The pretrained voice | The voice's takes of single sentences |
| 2 | | The voice of run 1 | The same, and paragraphs |
| 3 | `--recordings` | The voice of run 2 | The teacher's recordings, and the voice's takes beside them |

In runs 2 and 3, `--takes-of` is the pretrained voice.

**The error of the levels** (`level_error`). All the targets have the exact levels, so each answer of the network must have them, whatever the noise is. In the error of the frames a level is a very small part: the network learns the movement of the takes, and their chance goes into the level. So runs 2 and 3 have the squared error of the two levels of each sentence as one more error, with the weight `--level`.

- **Not too large.** With 20 the stress and the movement inside the words get weaker. With 4, the default, they stay.
- **Not at the start.** The pretrained voice is not near to the levels. Run 1 learns the takes first, without this error.

`--takes` is the folder of the takes, so all runs can use the same ones. `--targets` is a file of the targets, for more runs with the same texts.

#### What it gives

v0.0.26-george is the voice after run 2, and v0.0.27-george the voice after run 3.

| | v0.0.26-george | v0.0.27-george |
| --- | ---: | ---: |
| Distance of the melody from the teacher (`melody.excess`), semitones | 0.44 | 0.37 |
| Smooth links of two vowels, in the curves | 62% | 65% |
| Smooth links of two vowels, in the sound | 42% | 52% |
| Words that Whisper hears wrong, of 3,309 in 302 sentences | 38 | 40 |

The mean step from a sentence to the next one, over the 185 steps of 123 paragraphs that no training read. Each sentence is spoken alone, with 2 noises:

| | v0.0.26-george | v0.0.27-george |
| --- | ---: | ---: |
| Pitch before the last 0.5 s, semitones | 0.35 | 0.38 |
| Steps of more than 1.5 semitones there, of 185 | 1.5 | 1.5 |
| Pitch of the last 0.5 s, semitones | 0.50 | 0.61 |
| Pitch of the first 0.5 s, semitones | 1.84 | 1.76 |
| Loudness, dB | 0.54 | 0.55 |
| Loudness of the last 0.5 s, dB | 1.11 | 1.14 |
| Brightness, 5 to 8 kHz, dB | 0.86 | 0.88 |
| Brightness, 8 to 12 kHz, dB | 0.71 | 0.72 |
| Brightness, 12 to 18 kHz, dB | 0.70 | 0.73 |

How lively these sentences are:

| | v0.0.26-george | v0.0.27-george |
| --- | ---: | ---: |
| Range of the pitch before the last 0.5 s, semitones | 4.50 | 4.34 |
| Movement of the highs in time, dB | 6.17 | 6.14 |
| Contrast between the bands of the highs, dB | 4.01 | 3.95 |
| Speed of the pitch, semitones a second | 50.1 | 47.7 |
| Movement of the pitch inside the words, semitones | 3.55 | 3.35 |
| Strength of the stress, dB | 4.78 | 4.62 |
| Speed, sounds a second | 11.9 | 11.9 |

Four lessons in aula's engine, with the quantized voice file and 5 noises. A sentence jumps when its level before the last 0.5 s is more than 1.5 semitones from the mean of the two sentences before it and the two after it:

| | v0.0.26-george | v0.0.27-george |
| --- | ---: | ---: |
| Sentences that jump, of 286 | 4.2 | 3.2 |
| The same, sentences of up to 7 words, of 64 | 2.6 | 2.2 |

What is still weak:

- **A vowel can have another sound in the next word.** In "We open the only envelope", the two "o" differ by more than 10 dB in 86% of the takes of v0.0.27-george, in 88% of those of v0.0.26-george, and in 27% of the recordings of the teacher.
- **More steps make the melody worse.** The distance from the teacher was 0.37 after 1,000 and 2,000 steps, and 0.40 after 6,000.
- **The levels are not exact in the voice.** Those of the targets are exact, and the voice comes near to them. The end of a sentence is a little less steady after run 3.
- **The levels below 5 kHz** come from the sound part and not from a curve, so the alignment does not set them.

Jorge (v0.0.3-jorge and v0.0.4-jorge) has another alignment: the average of 4 takes, with the mean pitch of the whole sentence at one level, and with no rule for the loudness and the brightness: [his numbers](#the-alignment-of-jorge).

### The recordings at 48 kHz

The teacher gives 44.1 kHz, with sound up to about 20 kHz. `ming.py` stores it at 48 kHz. `scripts/ming_48k.sh` records the texts of a 24 kHz set again and makes the same set at 48 kHz:

```bash
bash scripts/ming_48k.sh check  en runs/157-48khz data/ming data/george/full-148-patterns-all   # 25 texts against the stored clips
bash scripts/ming_48k.sh render en runs/157-48khz data/ming data/george/full-148-patterns-all   # all the texts
bash scripts/ming_48k.sh set    en runs/157-48khz data/ming data/george/full-148-patterns-all data/george/full-157-48khz
```

- **The labels.** The seed of a text is its id, so most of the takes are the stored ones, and they keep their labels. The rounding of a batch can move a take to another one: `set` finds it (`difference` in `scripts/set_48k.py`) and makes new labels, with the same checks.
- **A part of the set.** The validation clips come first, then the training clips in a mixed order. `set` can run at any time, and the set then has the shards that are finished.
- **The disk.** 38 hours are 13 GB for the render, and as much for the set. Delete the render when the set is good.

The finished sets on R2. Each tar has a `.sha256` file beside it:

| Voice | Path | SHA-256 |
| --- | --- | --- |
| Jorge, Spanish | `r2:aula-voice/sets/full-171-jorge-48khz.tar` | `f2971c4a41f447a2e63d491f24b9f1639eff2fb64bd6d8916510adc205672bd2` |
| Cadu, Brazilian Portuguese | `r2:aula-voice/sets/full-176-cadu-48khz.tar` | `dfe899de1fa821867cb3844c3fe59e9aec96fc2a368e39f3e5b13444cc51d2a3` |

### The recordings of Jorge

Jorge is the Spanish voice ([issue #192](https://github.com/lucasavila00/aula-voice/issues/192)). His teacher is the one of George, with `language_id="es"`. The scripts are the same:

```bash
export G2P=<g2p.safetensors of Spanish> MORE=runs/171-jorge/more
python scripts/set_48k.py add --base <the set of Dora> --list texts/es-419/patterns.jsonl --aula <aula clone> --work $MORE
bash scripts/ming_48k.sh render es runs/171-jorge/main data/ming <the set of Dora>
bash scripts/ming_48k.sh set    es runs/171-jorge/main data/ming <the set of Dora> data/jorge/full-171-jorge-48khz
```

- **The texts.** Those of the Spanish set of Dora, 23,175, with the same validation clips. The recordings, the phonemes and all the labels are new.
- **New texts.** 5,488 with the sentence patterns ([texts/es-419/patterns.jsonl](../texts/es-419/patterns.jsonl)): 4,551 from 160 books of Project Gutenberg (412 of them with a tag that we put at their end), 272 of our own, and 665 with a letter that is a name ("el plan A no funcionó"). `scripts/pattern_texts.py --language es` chooses them.
- **What the teacher reads** (`aula_voice.data.said`). The text after the text step of aula, with "z", "ce" and "ci" written with "s": "la servesa". The teacher otherwise says some of them as in Spain. The hiss of "z", "ce" and "ci" was weak in 25% of the places as written, in 8% with "s", and in 6% of the real "s".
- **The forced aligner.** It has the labels of eSpeak NG for Spain. Those of one sound of our G2P count as one (`ONE_SOUND` in `aula_voice.data.sound_times`).

### The lengths against the recording

`python -m aula_voice.data.borders <set>` finds the start and the end of each hiss, and each burst, in the recording and compares them with the labels. 249 clips of Jorge, median of the recording less the label, and the part within 33 ms:

| Sound | Before rule 7 of `sound_times.py` | With it |
| --- | --- | --- |
| Burst, in a word | +10 ms, 96% | +10 ms, 96% |
| Start of a hiss, in a word | +3 ms, 99% | +3 ms, 99% |
| Start of a hiss after a pause | +36 ms, 42% | +2 ms, 100% |
| End of a hiss before a vowel, in a word | -20 ms, 88% | 0 ms, 100% |
| End of a hiss before "b", "d" or "g" of the next word | -38 ms, 33% | -2 ms, 100% |
| End of a hiss before another voiced consonant of the next word | -50 ms, 18% | +9 ms, 100% |
| End of a hiss before "p", "t" or "k", in a word | -54 ms, 3% | -54 ms, 3% |

The last row is no error: "p", "t" and "k" start at their burst, and the closure before it is part of the sound before. The labels and the test find a hiss with the same function, so the test says that the borders are there, and not that the function is right. The labels of George are from before rule 7.

### The training at 48 kHz

A voice at 24 kHz goes on at 48 kHz (`aula_voice.to_48k`). A frame keeps its time and a bin of the head keeps its 40 Hz, so the weights below 12 kHz are copied and the voice sounds the same there. The bins above 12 kHz start as the bin at 9.6 kHz, lower by 2.2 dB for each kHz.

```bash
# The sound part: 1,500 steps with the mel loss alone, then 4,000 steps with the critics.
bash scripts/sound_48k.sh runs/157-48khz/sound runs/158-pops/train/latest.pt data/george/full-157-48khz 1500 4000
# The network of the pitch, which also samples the levels of the highs: 10,000 steps.
bash scripts/pitch_48k.sh runs/157-48khz/pitch runs/153-text-meaning/electra/latest.pt states-electra data/george/full-157-48khz 10000
```

| Part | At 48 kHz |
| --- | --- |
| Harmonic source | The same limit, 2,500 Hz. `harmonic_limit` is a fraction of the sample rate, so the number is half. |
| Levels of the highs (`aula_voice.levels`) | The 35 bands of 200 Hz up to 12 kHz, and 8 bands of 1,000 Hz from 12 to 20 kHz. The teacher has almost nothing above 20 kHz. |
| Mel loss | 123 mels up to 24 kHz. The first 100 are those of 24 kHz. |
| Critics of Vocos | They hear the sound cut to 24 kHz, and start from the weights of the 24 kHz checkpoint. |
| Critics of BigVGAN | They hear all the sound, and start from the public weights for 44.1 kHz (`nvidia/bigvgan_v2_44khz_128band_512x`, MIT). |

| | |
| --- | --- |
| The set | 24,747 recordings. 3,071 are left out, and 21,676 clips stay: 30.4 h |
| The clips left out | 3,058 are new takes of texts whose readings were checked on the old take. The other 13 fail the checks of a new take |
| The sound part | 8 clips a step, and 6 GB at most on an 8 GB card. 4,000 steps with the critics take about 2.5 hours on an RTX 2070, and 24,000 take about 15 hours |
| The network of the pitch | About 20 minutes |

The two trainings are apart: the sound part learns from the levels of the recordings, and the network of the pitch never changes the sound part. `aula_voice.join` puts the sound part of the first in the voice of the second, and the release is made from that file (step 27 of the George recipe):

```bash
python -m aula_voice.join --sound runs/157-48khz/sound/train/milestone-00004000.pt --voice runs/157-48khz/pitch/train/latest.pt --out joined.pt
```

### A voice of another language

A new language starts from George, who has the sound of the teacher. `aula_voice.g2p.start --language es-419` makes the start: all the weights of George, new rows in both token tables for the sounds that English does not have (`NEW`), and 0 for the layer of the language model. Then the two trainings run as for George, with two differences:

- **The sound part** also trains what it reads of the text: the tokens, the encoder and the first stack (`aula_voice.pretrain --sound-part --text-part`). For George these stay as they are. `aula_voice.join --text-part` then takes them from the sound part.
- **The networks of the pitch and of the lengths** train with their text part (`aula_voice.learn_reading`, with no `--only-pitch`).

The words get their states from a text model of the language (`aula_voice.meaning`). For Spanish this is SELECTRA small (`Recognai/selectra_small`, Apache-2.0 on its model card).

### The Jorge recipe

These steps make the voice v0.0.3-jorge: the pretraining (steps 1 to 5), then the alignment (steps 6 and 7). v0.0.4-jorge has the same weights, and a G2P with the "sh" of Buenos Aires for ll and y ([docs/g2p.md](g2p.md#the-releases)). The recordings of Jorge have `ʝ` there, so the trainings keep the G2P of run 55. Steps 1 to 7 start from v0.0.21-george and the set of "The recordings of Jorge".

#### The pretraining of Jorge

`JORGE` is `data/jorge/full-171-jorge-48khz`: 26,920 training clips, and 38.8 hours with the validation clips.

```bash
# 1. The start: George with the sounds of Spanish. train-last-600.pt is v0.0.21-george on R2.
python -m aula_voice.g2p.start train-last-600.pt runs/171-jorge/sound/start.pt --language es-419
# 2. The states of the words.
python -m aula_voice.meaning selectra-small runs/171-jorge/states g2p.safetensors $JORGE:train $JORGE:validation $JORGE:patterns --layers 6,12 --device cpu
# 3. The networks of the pitch and of the lengths, with their text part.
python -m aula_voice.learn_reading --data $JORGE --init-from runs/171-jorge/sound/start.pt --text-states runs/171-jorge/states \
  --out runs/171-jorge/reading-20k --steps 20000 --text-learning-rate 2e-4
# 4. The sound part: 3,000 steps with the mel loss alone, then the steps with the critics. start.pt is there, so its second argument is not read.
MORE=--text-part CRITICS_FIRST=500 bash scripts/sound_48k.sh runs/171-jorge/sound runs/171-jorge/sound/start.pt $JORGE 3000 24000
# 5. The voice. This is v0.0.1-jorge.
python -m aula_voice.join --text-part --sound runs/171-jorge/sound/train/checkpoint-00006353.pt --voice runs/171-jorge/reading-20k/latest.pt --out jorge-0.0.1.pt
```

- **The critics** start from the public weights, because the checkpoint of v0.0.21-george has none.
- **Step 4 stopped at step 6,353 of 24,000.** The step of George for the holes of the highs (steps 29 to 32 of his recipe) was not done. So his sound is that of an early version.
- **The language model** is 22.4 of the 35.7 million numbers of the voice, because its table has 50,000 pieces of 256 numbers. So the file for aula is larger than that of George ([its storage](tools.md#a-voice-for-aula-one-release)).

**The word after "¿" or "¡".** The voice has no token for these two marks. The states of the pretraining had an error: "¿la" counted as one word, so each of its tokens had the mean over the mark and the word. Now `carry` (`aula_voice.g2p.states`) gives each token the states of its word alone, and so do the alignment, the release and aula. 180 texts that are not in the training compare the two in the voice of step 5:

| | As in its training | Now |
| --- | ---: | ---: |
| Error of the lengths against the teacher (RMS of the log) | 0.299 | 0.299 |
| Error of the pitch against the teacher, semitones | 3.15 | 3.13 |

151 of 11,395 lengths differ between them.

#### The alignment of Jorge

His alignment is not that of [this page](#alignment): the target is the average of chosen takes. Steps 6 and 7 run with `aula_voice.align` of the commit `fbfefb8`. `main/texts.jsonl` and `more/texts.jsonl` have the texts of the set. `without.jsonl` has the sentences of a listening page, which no training reads.

```bash
TEXTS="--language es --g2p g2p.safetensors --text-model selectra-small runs/171-jorge/states/scale.pt --takes runs/181-middle-jorge/takes
  --texts runs/171-jorge/main/texts.jsonl runs/171-jorge/more/texts.jsonl --without without.jsonl --eval-every 500"
# 6. The average of all the takes of v0.0.1-jorge.
python -m aula_voice.align --choice all $TEXTS --voice jorge-0.0.1.pt --out runs/181-middle-jorge/middle --steps 20000 --keep 5000 10000 15000 20000
# 7. The lively takes of v0.0.1-jorge, each at its exact level.
python -m aula_voice.align --choice lively $TEXTS --voice runs/181-middle-jorge/middle/step-00020000.pt --takes-of jorge-0.0.1.pt \
  --out runs/181-middle-jorge/b --steps 15000 --keep 2500 5000 10000 15000
python -m aula_voice.release runs/181-middle-jorge/b/step-00015000.pt out/ --text-model selectra-small runs/171-jorge/states/scale.pt
```

- **The steps.** In step 6 the error of the pitch on the 500 held sentences is almost flat at the end: 0.565 semitones at 10,000 steps, and 0.555 at 20,000. In step 7 the voice is the first kept step that is within 3% of the best kept one on these sentences, in the pitch, the spread of the pitch of one text, the energy and the speed: step 15,000.
- **The time** on an RTX 2070: about 1 hour 20 minutes for step 6, after about 40 minutes for the takes, and about 50 minutes for step 7.

The numbers are from aula's engine, with the quantized voice file. The alignment read none of the test sentences:

| | v0.0.2-jorge | v0.0.3-jorge |
| --- | ---: | ---: |
| The level of the whole sentence: spread between 60 test statements, semitones | 0.40 | 0.24 |
| The same level: step to the next sentence, in a passage of a lesson, semitones | 0.52 | 0.25 |
| The largest step in that passage, semitones | 1.52 | 0.52 |
| Sentences of two lessons that jump, with the level of the whole sentence | 0 of 127 | 0 of 127 |
| The same, with the level before the last 0.5 s | 17 of 127 | 13 of 127 |
| Range of the pitch in a sentence, before its last 0.5 s, semitones | 4.07 | 4.09 |
| The end of 14 questions that rise, against the rest of the question, semitones | 3.34 | 3.13 |
| 28 sentences, each from 16 noises. Spread of the mean pitch, semitones | 0.33 | 0.22 |

v0.0.2-jorge learned in one run from the lively takes of v0.0.1-jorge, and the takes did not move. A very short question between two statements can still jump: "¿Por qué tres veces?" is a question that rises.

## The George recipe

These steps make the voice v0.0.27-george: the pretraining (steps 1 to 32), then the alignment (steps 33 to 36). The runs resume from their own checkpoints: run the same command again after a stop.

The voice reads the phonemes of our G2P ([docs/g2p.md](g2p.md)). The teacher is Ming-3.0-tts-0.5B with its voice `UK_George`.

### The sets

| Set | What it holds | Script | On R2 |
| --- | --- | --- | --- |
| full-014-george | The texts of full-013 and the short texts, spoken by George | `scripts/george_data.sh` (the render: `scripts/george_shard.sh`) | No |
| full-015-george | full-014-george and the intonation texts of [issue #183](https://github.com/lucasavila00/aula-voice/issues/183) | `scripts/george_intonation.sh` | No |
| full-016-george-g2p | full-015-george with the phonemes of our G2P and new durations. The audio is the same. | `python -m aula_voice.data g2p` ([docs/g2p.md](g2p.md#a-voice-that-reads-it)) | `r2:aula-voice/sets/full-016-george-g2p-labels.tar.zst` has the labels, not the audio |
| full-140-george-hyphen | full-016-george-g2p with the hyphen in its phonemes ("The hyphen" above) | `scripts/george_hyphen.py` | No |
| full-148-patterns-all | full-140-george-hyphen and the recordings of "The sentence patterns" above | `scripts/george_patterns.sh` | No |
| full-157-48khz | The texts of full-148-patterns-all, recorded again at 48 kHz ("The recordings at 48 kHz" above) | `scripts/ming_48k.sh` | No |

The recordings at 24 kHz are not on R2. To make them again, record the texts with the scripts of the table: the teacher is public, and the seed of a text is its id. `r2:aula-voice/sets/george-render/texts/` has the texts of full-014-george (`train.jsonl` and `short.jsonl`). Put full-015-george into `data/sets/` before the training.

### Pretraining

1. Get arm 37 at step 70,000: `r2:aula-voice/runs/37-george-main/milestone-00070000.pt`. To make it again, make full-014-george with `scripts/george_data.sh`, then train arm 37 from step 0 on it, to step 70,000. It uses the recipe of [issue #167](https://github.com/lucasavila00/aula-voice/issues/167) with `--pitch-labels exact`:

   ```bash
   STEPS=70000 bash scripts/arm37.sh data/sets/full-014-george runs/37-george-main
   ```

2. Fine-tune arm 37 at step 70,000 on full-015-george, to step 200,000. This is arm 39. It adds `--short-windows --prosody-critic 1` and starts the critics and the full teacher forcing at once (`--teacher-hold 0 --teacher-ramp 1 --gan-start 0`):

   ```bash
   bash scripts/arm39.sh data/sets/full-015-george runs/37-george-main/milestone-00070000.pt \
     runs/39-george-prosody-critic runs/39-george-prosody-critic.log
   ```

   Its step 200,000 is the release [v0.0.1-george](https://github.com/lucasavila00/aula-voice/releases/tag/v0.0.1-george). The later milestones sound worse.

3. Fine-tune arm 39 at step 200,000 on full-015-george, to step 50,000. This is arm 41. It adds the noise rule (`--unvoiced-noise 4000`), and it also starts from the critics of arm 39 (`--init-critics`). The learning rate starts at 5e-5 and halves every 10,000 steps:

   ```bash
   bash scripts/arm41.sh data/sets/full-015-george runs/39-george-prosody-critic/milestone-00200000.pt \
     runs/41-george-unvoiced-noise runs/41-george-unvoiced-noise.log
   ```

   Its step 50,000 is the release [v0.0.2-george](https://github.com/lucasavila00/aula-voice/releases/tag/v0.0.2-george). It reads misaki's phonemes.

4. Fine-tune arm 41 at step 50,000 on full-016-george-g2p, to step 5,000. This is arm 44. The new symbols start from the rows of the same sounds, and the learning rate starts at 1.5e-4:

   ```bash
   bash scripts/arm44.sh data/sets/full-016-george-g2p runs/41-george-unvoiced-noise/milestone-00050000.pt \
     runs/44-george-new-g2p runs/44-george-new-g2p.log
   ```

   Its step 5,000 is the release [v0.0.3-george](https://github.com/lucasavila00/aula-voice/releases/tag/v0.0.3-george).

5. Teach the head of arm 44 at step 5,000 the rule of the fast movement of the envelope, for 5,000 steps ("A voice learns its own rule" above). This is arm 81. It takes about 40 minutes on an RTX 2070:

   ```bash
   bash scripts/arm81.sh data/sets/full-016-george-g2p runs/44-george-new-g2p/milestone-00005000.pt runs/81-george-learns-rule
   ```

6. Release its `milestone-00005000.pt`. This is v0.0.6-george. The checkpoint does not say which phonemes it reads, so give them:

   ```bash
   uv run --frozen python -m aula_voice.release runs/81-george-learns-rule/milestone-00005000.pt out/ --g2p aula-en
   ```

7. v0.0.7-george is the same checkpoint, with the equalizer of its `config.json`. To make it again, put the value of `student_config.eq` of that file in `eq.json`:

   ```bash
   uv run --frozen python -m aula_voice.release runs/81-george-learns-rule/milestone-00005000.pt out/ --g2p aula-en --eq eq.json
   ```

8. Train the network that samples the pitch, from arm 81 at step 5,000, for 60,000 steps ("The predictor that samples" above). This is arm 84:

   ```bash
   bash scripts/arm84.sh data/sets/full-016-george-g2p runs/81-george-learns-rule/milestone-00005000.pt runs/84-george-flow
   ```

9. Release its `milestone-00060000.pt` with the flat equalizer. This is v0.0.8-george:

   ```bash
   uv run --frozen python -m aula_voice.release runs/84-george-flow/milestone-00060000.pt out/ --g2p aula-en --eq scripts/george_eq.json
   ```

10. Train the network that samples the lengths, from arm 84 at step 60,000 ("The lengths" above). This is arm 89:

    ```bash
    bash scripts/arm89.sh data/sets/full-016-george-g2p runs/84-george-flow/milestone-00060000.pt runs/89-george-durations
    ```

11. Release its `best.pt` (step 10,000), with the flat equalizer. This is v0.0.9-george:

    ```bash
    uv run --frozen python -m aula_voice.release runs/89-george-durations/best.pt out/ --g2p aula-en --eq scripts/george_eq.json
    ```

12. Train the acoustic stack and the head, from arm 89 at step 10,000 ("The sound part" above). This is arm 132:

    ```bash
    bash scripts/arm132.sh data/sets/full-016-george-g2p runs/89-george-durations/best.pt runs/132-both-critics
    ```

13. Release its step 10,000, with the flat equalizer. This is v0.0.10-george:

    ```bash
    uv run --frozen python -m aula_voice.release runs/132-both-critics/milestone-00010000.pt out/ --eq scripts/george_eq.json
    ```

14. Train arm 132 on. v0.0.12-george has its step 20,000 and v0.0.13-george its step 27,000, each with the equalizer of its tag. The next run starts from step 28,516:

    ```bash
    STEPS=28516 bash scripts/arm132.sh data/sets/full-016-george-g2p runs/89-george-durations/best.pt runs/132-both-critics
    ```

15. Teach the network of the pitch the levels of the highs, for 20,000 steps ("The levels of the highs" above). It takes about 30 minutes on an RTX 2070:

    ```bash
    uv run --frozen python -m aula_voice.learn_flow --levels --data data/sets/full-016-george-g2p \
      --init-from runs/132-both-critics/latest.pt --out runs/137-high-levels/flow --steps 20000 --milestone-every 5000
    ```

16. Put this network (its `prosody_flow` weights) and the critics of arm 132 in one checkpoint. `level_in` and `level_out` are 0 in it. Then train the sound part with the levels and with both sets of critics, for 5,000 steps. This is arm 137:

    ```bash
    STEPS=5000 bash scripts/arm132.sh data/sets/full-016-george-g2p runs/137-high-levels/start-critics.pt runs/137-high-levels/critics \
      --high-levels --init-critics --gan-start 0
    ```

17. Release the voice of its step 5,000, with the flat equalizer. This is v0.0.14-george:

    ```bash
    uv run --frozen python -m aula_voice.release runs/137-high-levels/critics/milestone-00005000.pt out/ --eq scripts/george_eq.json
    ```

18. Teach the hyphen to the networks of the pitch and of the lengths ("The hyphen" above), from the networks of step 15. The row of the hyphen starts from the one that an earlier run of 10,000 steps learned, and not from the space. `learn_symbol` has no option for this: `start` of `learn_symbol.py` must set `tokens.weight[26]`. The checkpoint of this run on R2 has the learned row:

    ```bash
    .venv/bin/python -m aula_voice.learn_symbol --data data/sets/full-140-george-hyphen \
      --init-from runs/137-high-levels/flow/milestone-00020000.pt --out runs/142-hyphen-page/voice --steps 5000
    ```

19. Put the row of the hyphen, `prosody_flow` and `duration_flow` of its step 5,000 in the voice of v0.0.14-george. Release this voice with the command of step 17. This is v0.0.15-george.

20. Train the sound part of step 16 on, to step 20,000: run its command again with `STEPS=20000`. Put its `acoustic_stack` and `head` in the voice of v0.0.15-george (`python -m aula_voice.join`). The networks of the pitch and of the lengths do not change. Release this voice with the command of step 17. This is v0.0.16-george.

21. v0.0.17-george is the same checkpoint as v0.0.16-george, with the equalizer of the voiced frames:

    ```bash
    uv run --frozen python -m aula_voice.release milestone-00020000.pt out/ --eq scripts/george_voiced_eq.json
    ```

22. Teach the networks of the lengths and of the pitch the new recordings and the meaning of the words ("The meaning of the words" above), with their own text part. Get google/electra-small-discriminator from Hugging Face, at the revision fa8239aadc095e9164941d05878b98afe9b953c3. The start is the voice of step 20, which never read the new recordings. It takes 7,000 steps:

    ```bash
    python -m aula_voice.meaning electra-small-discriminator states-electra data/george/full-140-george-hyphen/g2p.safetensors \
      data/george/full-148-patterns-all:train data/george/full-140-george-hyphen:validation data/george/full-148-patterns-all:patterns --layers 6,12
    python -m aula_voice.learn_reading --data data/george/full-148-patterns-all --validation-data data/george/full-140-george-hyphen \
      --init-from milestone-00020000.pt --out runs/153-text-meaning/electra --steps 7000 --text-learning-rate 2e-4 --text-states states-electra
    ```

23. Release its last step. The sound part is that of v0.0.17-george. This is v0.0.18-george:

    ```bash
    python -m aula_voice.release runs/153-text-meaning/electra/latest.pt out/ --eq scripts/george_voiced_eq.json \
      --text-model electra-small-discriminator states-electra/scale.pt
    ```

24. Train the sound part of step 20 on, to step 22,000 (`STEPS=22000`). Then give it the pops, for 1,000 steps. This is run 158:

    ```bash
    STEPS=1000 bash scripts/arm132.sh data/sets/full-016-george-g2p runs/137-high-levels/critics/latest.pt runs/158-pops/train \
      --high-levels --pops --init-critics --gan-start 0
    ```

25. Record the texts again at 48 kHz ("The recordings at 48 kHz" above).

26. Train the sound part from step 24 and the network of the pitch from step 22 at 48 kHz ("The training at 48 kHz" above).

27. Join the two, and release the voice with no equalizer. This is v0.0.19-george:

    ```bash
    python -m aula_voice.join --sound runs/157-48khz/sound/train/milestone-00004000.pt --voice runs/157-48khz/pitch/train/latest.pt --out joined.pt
    python -m aula_voice.release joined.pt out/ --text-model electra-small-discriminator states-electra/scale.pt
    ```

28. Train the sound part of step 26 on, to step 24,000: run its command again with 24000 as the last number. The network of the pitch does not change. Then join and release as in step 27, with `milestone-00024000.pt`. This is v0.0.20-george.

29. Teach the network of the pitch with the curves that it gives ("The holes of the highs" above). It starts from the network of step 26:

    ```bash
    python -m aula_voice.learn_curves --data data/george/full-157-48khz --init-from runs/157-48khz/pitch/train/latest.pt \
      --text-states states-electra --out runs/164-loudness/curves/peaks
    ```

30. Join it with the newest sound part, and make its curves for 2,400 clips:

    ```bash
    python -m aula_voice.join --sound start.pt --voice runs/164-loudness/curves/peaks/latest.pt --out joined.pt
    python -m aula_voice.own_curves --voice joined.pt --data data/george/full-157-48khz --text-states states-electra --out own-curves.pt
    ```

31. Train the sound part on them. `start.pt` is the checkpoint of the sound part with its critics:

    ```bash
    python -m aula_voice.pretrain --data data/george/full-157-48khz --sound-part --high-levels --pops --switch-data --no-preload \
      --head convnext-src --pitch-labels exact --source-phase seeded --source-aperiodic --harmonic-limit 0.0521 --source-fade 1 --head-fft 1200 \
      --unvoiced-noise 4000 --breath-noise --learning-rate 1e-4 --warmup 50 --lr-half-life 400 --batch-frames 12800 --max-batch 6 \
      --crop-samples 32768 --crops 1 --sample-every 0 --no-export-check --save-minutes 600 --keep 1 \
      --out runs/166-sound/train-last --init-from start.pt --init-critics --critic-weights 0.641 1.3051 --gan-start 0 --steps 750 \
      --own-curves own-curves.pt --eval-every 750 --latest-every 150 --milestone-every 150
    ```

32. Join and release as in step 27, with `runs/166-sound/train-last/milestone-00000600.pt` and `runs/164-loudness/curves/peaks/latest.pt`. This is v0.0.21-george.

**What these steps give again.** The sound part of v0.0.21-george went through four trainings. They started from the run of step 28 at its step 26,500, and had 2,000, 500, 750 and 600 steps. The first three had earlier versions of the losses in `holes.py`, which are not in the code. Step 31 is the last one, and its `start.pt` is the result of the first three. That file is not public. The steps from 26,500 with the code of today alone were not tried, so they can need another number of steps and give another voice.

| | On an RTX 2070 |
| --- | --- |
| Step 29 | 2,000 steps, about 15 minutes |
| Step 30 | On the CPU, about 10 minutes |
| Step 31 | 600 steps, about 30 minutes, and 4.4 GB at most |

| Validation of step 22 | v0.0.17-george | The same training with no language model | v0.0.18-george | The teacher against itself |
| --- | ---: | ---: | ---: | ---: |
| The pitch of the words: correlation with the teacher | 0.774 | 0.780 | 0.807 | 0.847 |
| The lengths of the words: correlation with the teacher | 0.950 | 0.955 | 0.963 | 0.978 |

### The sound part

The acoustic stack and the head make the sound from the pitch, the voicing, the energy and the lengths. From v0.0.9-george, these two parts trained for 10,000 more steps for v0.0.10-george, for 20,000 for v0.0.12-george, and for 27,000 for v0.0.13-george (`--sound-part`). For v0.0.14-george they trained from step 28,516, for 5,000 steps, with the levels of the highs as an input (`--high-levels`). v0.0.15-george has the sound part of v0.0.14-george. For v0.0.16-george the same run went on to 20,000 steps, and v0.0.17-george and v0.0.18-george have the same weights in these two parts. v0.0.19-george has the sound part at 48 kHz (steps 24 to 26 of the recipe), at step 4,000 with the critics, and v0.0.20-george has step 24,000 of the same run. v0.0.21-george has the sound part of step 31, which trained on from step 26,500 of that run.

```bash
bash scripts/arm132.sh data/sets/full-016-george-g2p runs/89-george-durations/best.pt runs/132-both-critics
```

The target is the teacher's recording. The two parts get the pitch, the voicing, the energy, the lengths and, with `--high-levels`, the levels of the highs of the recording. The loss has two parts:

- **The mel loss of Vocos:** the distance of the log mel spectrograms (100 mels), with weight 45.
- **Two sets of critics:** those of Vocos and those of BigVGAN v2. A critic is a network that learns to tell the recording from the voice. Each critic gives a score loss and a feature loss (the distance of its inner values).

| Set | Its critics | Its weight for the voice |
| --- | --- | --- |
| Vocos (`src/aula_voice/critics.py`) | 5 on the periods of the wave, 3 on the STFT | 0.641 |
| BigVGAN v2 (`src/aula_voice/bigvgan_critics.py`) | 5 on the periods of the wave, 3 on the constant-Q transform | 1.3051 |

With these weights, both sets together push the voice as strongly as Vocos's critics alone do beside the same mel loss.

The critics start from public weights, which the code downloads from Hugging Face. For the first 500 steps, only the critics train: they learn this voice first. The optimizer is AdamW with a constant rate of 2e-4, and no gradient is clipped. The critics run one at a time, so the training fits on an 8 GB card.

### Alignment

[How it works](#alignment). Steps 33, 34 and 36 read the same takes of v0.0.21-george. The texts are on R2, with their [SHA-256](#the-checkpoints-on-r2). They come from the text step of aula at the commit `883d7ebc`. `train.jsonl` and `short.jsonl` are the texts of the set of v0.0.21-george, `intonation.jsonl` has those that `scripts/intonation_texts.py` makes, and `without.jsonl` has the sentences of the listening pages, which no training reads.

33. Teach the energetic takes, from the pretrained voice:

    ```bash
    TEXTS="--g2p g2p.safetensors --text-model electra-small-discriminator scale.pt --without without.jsonl --takes runs/267-george-steps/takes
      --texts train.jsonl short.jsonl intonation.jsonl patterns.jsonl"
    python -m aula_voice.align $TEXTS --level 0 --voice train-last-600.pt --out runs/267-george-steps/e-pre --steps 12000 --eval-every 3000 --keep 9000
    ```

    It learns from 38,244 sentences. Stop it after step 9,000: the next step starts from `step-00009000.pt`. The learning rate is that of a run of 12,000 steps, so it is not 0 at step 9,000.

34. Teach the same takes with the error of the levels, also in paragraphs:

    ```bash
    python -m aula_voice.align $TEXTS --paragraphs paragraphs-made.jsonl --voice runs/267-george-steps/e-pre/step-00009000.pt --takes-of train-last-600.pt \
      --out runs/267-george-steps/g-e --steps 12000 --eval-every 3000 --keep 3000 6000 9000 12000
    ```

    It learns from 38,244 sentences and 10,240 paragraphs. This is v0.0.26-george.

35. Record the teacher, and label the recordings as the set of the pretrained voice:

    ```bash
    python -m aula_voice.data.recordings texts --texts train.jsonl short.jsonl intonation.jsonl patterns.jsonl --without without.jsonl --g2p g2p.safetensors --out rec/texts.jsonl
    MING_DTYPE=fp32 data/ming/venv/bin/python src/aula_voice/data/ming.py --texts rec/texts.jsonl --out rec/render --batch 24 --ming-code data/ming/code --ming-weights data/ming/weights
    python -m aula_voice.data.recordings labels --texts rec/texts.jsonl --render rec/render --g2p g2p.safetensors --set full-016-george-g2p/manifest.json --out rec/labels
    ```

36. Teach the melodies of the recordings:

    ```bash
    python -m aula_voice.align $TEXTS --paragraphs paragraphs-made.jsonl --recordings rec/labels --voice runs/267-george-steps/g-e/step-00012000.pt --takes-of train-last-600.pt \
      --out runs/270-george-object/m-third --steps 6000
    python -m aula_voice.release runs/270-george-object/m-third/best.pt out/ --text-model electra-small-discriminator scale.pt
    ```

    The best step is 1,000. The checkpoint is the whole voice, so there is nothing to join. This is v0.0.27-george. v0.0.28-george has the same weights, and another storage of the file for aula.

v0.0.27-george learned from 3,827 recordings (3.5 hours), 2,784 sentences and 451 paragraphs of its own (3.5 hours). Scripts made its recordings and its targets (`scripts-and-numbers.tar` below). No voice was trained with steps 35 and 36 as they are here. From the same recording they give the same target, but they do not always choose the same one. Of 908 recorded texts, 656 have the same recording as target, 108 are left out and 144 have another one. The reasons:

- **The links.** The scripts looked only for links after "i" and "u". The program looks for links after each vowel.
- **The smoothness.** The scripts measured it in the sound of the recordings. The program reads the curves, as for the takes of the voice.
- **The liveliness.** The scripts measured it with the voicing of the pitch tracker. The program uses the voicing that the voice learns. With two recordings that are equally lively, each takes the first one in its list.
- **The middle recording of a text.** The scripts had all the recordings of a text, and this comparison had only those that they kept.
- **The voice's own takes.** Of 1,940 sentences, 1,782 have the same take as target, and 116 are left out.

| | On an RTX 2070 |
| --- | --- |
| Step 33 | 9,000 steps, about 45 minutes, after about 30 minutes for the takes |
| Step 34 | 12,000 steps, about 1 hour with the checks, after about 50 minutes for the takes of the paragraphs |
| Step 35 | About 1,000 recorded texts an hour, and 20 recordings a second for their borders |
| Step 36 | 6,000 steps, about 32 minutes, and 8 minutes for the checks of the melody |

### The checkpoints on R2

The checkpoints up to v0.0.18-george have a `.sha256` file beside them.

| Checkpoint | Path | SHA-256 |
| --- | --- | --- |
| Arm 37 at 70,000 | `r2:aula-voice/runs/37-george-main/milestone-00070000.pt` | `bd5b74bd4eba0edce0b17770cd593b7c046797db64ee78fb3420cb7194d815f0` |
| Arm 39 at 100,000 | `r2:aula-voice/runs/39-george-prosody-critic/milestone-00100000.pt` | `b77533383b410f78fb13cf07ba0a94e2acf8a56ead4ed3fcea80229eb14d15bb` |
| Arm 39 at 150,000 | `r2:aula-voice/runs/39-george-prosody-critic/milestone-00150000.pt` | `ceba72801dac86f0ad66a61b4994fd100d43c87c1fa8218c205b9fd6f6f18490` |
| Arm 39 at 200,000 (v0.0.1-george) | `r2:aula-voice/runs/39-george-prosody-critic/milestone-00200000.pt` | `b97404d4a3ce0de14a49876d612f786d0c9bca480d88cf965673a3fd759fe16d` |
| Arm 41 at 50,000 (v0.0.2-george) | `r2:aula-voice/runs/41-george-unvoiced-noise/milestone-00050000.pt` | `390a36a7ceb7c6da34430f5a639c3e9688114963d0117800b22dc3578db994a6` |
| Arm 44 at 5,000 (v0.0.3-george) | `r2:aula-voice/runs/44-george-new-g2p/milestone-00005000.pt` | `94db234ac238ea3658632fe4ca3384ce88059518b17f59765d06ea925f4374ee` |
| Arm 81 at 5,000 (v0.0.6-george) | `r2:aula-voice/runs/81-george-learns-rule/milestone-00005000.pt` | `64ae08844deb325ba0ca60ec650d96649509ab1841bc96b1d20b380ebfc33355` |
| Arm 84 at 60,000 (v0.0.8-george) | `r2:aula-voice/runs/84-george-flow/milestone-00060000.pt` | `73b0c42adb7af1778c3f08b679a0f4091df6ed2e9b2f4a27ffc77b8a7c798569` |
| Arm 89 at 10,000 (v0.0.9-george) | `r2:aula-voice/runs/89-george-durations/milestone-00010000.pt` | `d1f37e9ab420d824da7b109f30fd3aa91757bb2e64d2d33e92078f70a9243217` |
| Arm 132 at 10,000 (v0.0.10-george), the voice only | `r2:aula-voice/runs/132-both-critics/milestone-00010000.pt` | `f82b231ab0328d0213888980c087af9589b431be9b84679521286881afae94bb` |
| Arm 132 at 20,000 (v0.0.12-george), the voice only | `r2:aula-voice/runs/132-both-critics/milestone-00020000.pt` | `9bd011f4f0ead8ae1e1986a8316b2637537ed79b05c633dcb1986c50b0c9d6a8` |
| Arm 132 at 27,000 (v0.0.13-george), the voice only | `r2:aula-voice/runs/132-both-critics/milestone-00027000.pt` | `42cd4523f27173476eeb01163b109ab4c646e8470660ea6df228546d1a625c3d` |
| Arm 137 at 5,000 (v0.0.14-george), the voice only | `r2:aula-voice/runs/137-high-levels/milestone-00005000.pt` | `2c38cbd12a203a8fdceb6dbbbcc9ac0ea37005b8b1541d526c210201ce7bf9dd` |
| Arm 142 at 5,000: the row of the hyphen and the two networks of v0.0.15-george (step 19 of the recipe) | `r2:aula-voice/runs/142-hyphen-page/voice/milestone-00005000.pt` | `615864d9e464c27dd37dfc66e36c44357a784ad1c0a6512023198cd9b19ca62f` |
| v0.0.16-george, the voice only: the sound part of arm 137 at 20,000 in v0.0.15-george (step 20 of the recipe) | `r2:aula-voice/runs/144-release-0.0.16/milestone-00020000.pt` | `a6f88b499b2edbbab4479767628add923561dec6682dc637c350424850ce5435` |
| v0.0.18-george (step 22 of the recipe) | `r2:aula-voice/runs/154-release-0.0.18/milestone-00007000.pt` | `1ec7529594a8e090fe4ee2e9a7b0fb3975048c38ccf72ceffd6c16a58d7bc036` |
| The scale of the states of v0.0.18-george, v0.0.19-george, v0.0.20-george, v0.0.21-george, v0.0.22-george, v0.0.23-george, v0.0.24-george, v0.0.25-george, v0.0.26-george and v0.0.27-george | `r2:aula-voice/runs/154-release-0.0.18/scale.pt` | `7ac0292edda9920290ca1702f2dd634c9c832924f5ae46f5d44c0fb940f866f1` |
| v0.0.19-george (step 27 of the recipe) | `r2:aula-voice/runs/160-release-0.0.19/joined-4000.pt` | `f5f285e00bf23da5258ee09e67793f7396762d692cb835d34beadb6b56e21af2` |
| v0.0.20-george (step 28 of the recipe) | `r2:aula-voice/runs/162-release-0.0.20/joined-24000.pt` | `145be490caa3a68bbe8d0f457e2937690b058fabae82839d8af4dc3bc2317557` |
| v0.0.21-george (step 32 of the recipe) | `r2:aula-voice/runs/168-release-0.0.21/train-last-600.pt` | `e80ee1908c82a71ab56dc760a993b9318a27c0204e0b95c27e923e475765cf8d` |
| v0.0.22-george | `r2:aula-voice/runs/173-release-george-0.0.22/step-00100000.pt` | `8ba59311b9260580e833f9608a5f80491c702a496b2955dc8c9937514441e950` |
| v0.0.23-george | `r2:aula-voice/runs/177-release-george-0.0.23/step-00010000.pt` | `a30f97b09a1e36d02447a4cca70076a87bbfcbcec7f0d945dfc24dc2d2e223ea` |
| v0.0.24-george | `r2:aula-voice/runs/180-release-george-0.0.24/step-00010000.pt` | `35c56f7cb3030c8a722e594da6ad39f439d73a3e0fc25efb977966fcda0808bf` |
| v0.0.25-george | `r2:aula-voice/runs/267-release-george-0.0.25/step-00012000.pt` | `3aafc2419945e245ed85fe234cdf7dccab8ab6a311d52b320482a98605b51e49` |
| The start of v0.0.25-george | `r2:aula-voice/runs/267-release-george-0.0.25/start-step-00015000.pt` | `8dbee2d17a128ac6abb183c226007ffbe2e7cca558a158b33cc6e8a3d528ed3a` |
| v0.0.25-george with the optimizer | `r2:aula-voice/runs/267-release-george-0.0.25/latest-00012000.pt` | `ea705d599689cb5c4e4f2fcde562f039c831dd4dbe9c55a0850094c16f7d5c57` |
| Step 33 at 9,000, the start of step 34 | `r2:aula-voice/runs/267-release-george-0.0.26/start-step-00009000.pt` | `c4031fa0edd5c36d65cc873bdc728442fa08545d8ae302113698797077a037d3` |
| v0.0.26-george (step 34 of the recipe) | `r2:aula-voice/runs/267-release-george-0.0.26/step-00012000.pt` | `5cb63505b9432c466e70594d652c2df629154ab34b32e879abf7cf7b87dea974` |
| Step 34 at 12,000, with the optimizer: the training can go on from it | `r2:aula-voice/runs/267-release-george-0.0.26/latest-00012000.pt` | `1067829871425a7fafe2528c9f10ec4bb0634a90b0cc6963855e424879278691` |
| The code and the commands of steps 33 and 34, as they ran | `r2:aula-voice/runs/267-release-george-0.0.26/code.tar.gz` | `f7fba2159a791d5153a28b5fddd8ec3e432171f8387c6400a927b55ebb309566` |
| v0.0.27-george (step 36 of the recipe) | `r2:aula-voice/runs/267-release-george-0.0.27/step-00001000-fixed.pt` | `b3888dadbe6275a3dc4c13ac05826ffaf114c52de2a13d0c53ac1e001052dc19` |
| The targets of v0.0.27-george | `r2:aula-voice/runs/267-release-george-0.0.27/mix3.pt` | `948a44b2f387656c6e33bd1b6064fb8777d19a1c1aa879aac745aece2e1e143f` |
| The recordings of v0.0.27-george: the chosen take of each text | `r2:aula-voice/runs/267-release-george-0.0.27/rec/clips.tar` | `bbda70548d3c7e922dc3a4d2d5ae81767c2d44812c444ff34fafeb4df41a48bb` |
| The scripts of v0.0.27-george, and its numbers | `r2:aula-voice/runs/267-release-george-0.0.27/scripts-and-numbers.tar` | `db716a25f50a2b30b003f8cc5fdec1b2ce7488a23c32e7de482cf88e65ef6359` |
| v0.0.1-jorge, joined | `r2:aula-voice/runs/171-release-jorge-0.0.1/jorge-0.0.1.pt` | `396511269a872e97a1db923b9a14e9e8bd2bc9a75afe289f8008066f4212a26a` |
| v0.0.2-jorge | `r2:aula-voice/runs/178-release-jorge-0.0.2/step-00015000.pt` | `011f49b52cc83b91e3b88ea3e78aef4187ea1f2629e19aba3551278d130fff42` |
| Jorge after step 6 of his recipe: the average of all the takes | `r2:aula-voice/runs/181-release-jorge-0.0.3/middle-step-00020000.pt` | `2a40a6fd9fb36e22587d1efee82a183a742b4cc20c0f02320b6f14f3540c98a3` |
| v0.0.3-jorge and v0.0.4-jorge (step 7 of the Jorge recipe) | `r2:aula-voice/runs/181-release-jorge-0.0.3/step-00015000.pt` | `a8b1ec235fed3ffe5ab08d5b3b040e6255ed3cdee1fad2105d74853069951b2e` |
| The sound part of v0.0.1-jorge at step 6,353, with the critics and the optimizers: the training can go on from it | `r2:aula-voice/runs/171-release-jorge-0.0.1/checkpoint-00006353.pt` | `9ef341037d789381b5507c4a35673cafd04670813c31af249f1c146d7dfde6ef` |

The texts of steps 33 and 34, each with a `.sha256` file beside it:

| File in `r2:aula-voice/runs/267-release-george-0.0.25/` | What it has | SHA-256 |
| --- | --- | --- |
| `train.jsonl` | The train list | `0f1b6bc8be07e228bbc6106a07e3652b84c6edf004eb542e4604c7a9f242e5fd` |
| `short.jsonl` | The short texts | `4bd8e54f8f07243ef06b4de53847dbcb60d0912b3c33d9a6e68335995a328633` |
| `intonation.jsonl` | The texts of `scripts/intonation_texts.py` | `fb5bed7677541a5f30db6fe7aa2cce4fecc3df610e567c25ed4b6c64c057276c` |
| `patterns.jsonl` | The patterns | `60ff22e222f4083c5726cae83815cada715bd2b8012244fabb749abd674bf434` |
| `without.jsonl` | The texts that no training reads | `c2a134dd1333dcd9855e1b98aca4442f1a68c86614302c40c19934af2567c0f8` |
| `paragraphs-made.jsonl` | The 10,740 paragraphs, 500 of them held out | `a3cd6cc41b459a81feee5af4fa9d24264db441c7adc1a1d0ba5c93aa3246c556` |
| `paragraph-texts.jsonl` | The 10,992 texts that `scripts/paragraph_texts.py` gives, each with its source and its license | `74fe60b8f2852e2634a5fa59b3bc1dfc923d993395a23f4c870e7b5f702986d9` |

## The pitch stress test

Probe 0 of the listening page is a pitch stress test: "It runs at twenty-four kilohertz. Kilohertz, not megahertz. The narrator reads every paragraph of the lesson in one breath." It has stressed syllables in numbers and units, a contrast, and a long phrase. Two numbers measure it (`scripts/listen_step.py`). The student speaks the probe on Kokoro's own durations, so its frames are Kokoro's frames. We compare its pitch curve (the pitch and voicing that its head gets) with Kokoro's F0 curve (`/encoder/Reshape_output_0`). A frame is voiced in the measure when its pitch is between 50 and 600 Hz. **Error** is the mean absolute difference in cents on the frames that both curves call voiced. **Glide** measures the "auto-tune" sound, where the pitch holds one level in each sound and then jumps to the next. In each token window, we subtract from each curve its own mean over the frames that are voiced in both (windows with at least 3 such frames). Glide is the RMS of the student's remainder divided by the RMS of Kokoro's. Kokoro is 1. A curve that holds one level in each window and jumps between windows is 0, even when its levels are right. A shift of the whole curve changes the error, but not the glide. Run 1 at 300k has an error of 53 cents and a glide of 0.56: it keeps only about half of Kokoro's movement inside each sound. Its glide stays near 0.55 from 10k to 300k, so more training does not fix it. Runs 1 and 3 learned from pYIN labels, and pYIN on Kokoro's audio has a glide of about 0.78 against Kokoro's F0, so the labels were already flatter. Run 2 (RMVPE labels) is near 0.8. Run 4 (Kokoro's F0 as the label) is 1.22 at 10k. The audio follows the curve: pYIN on run 1's audio is a median of 9 cents from the curve that its head gets.

The glide is a root mean square (RMS). Thus it cannot tell a smooth rise or fall from a wobble from frame to frame: both make it larger. Three more measures separate them (`movement` in `scripts/listen_step.py`; `scripts/shared_eval.py` uses the same code). Each is the student's value divided by Kokoro's, on the same frames, so Kokoro is 1.

- **Smooth glide** is the glide after a light smoothing of both curves. In each run of consecutive frames of a token window, each frame gets the value at that frame of a straight line fit to 3 frames: the frame and its two neighbours (this is their mean), or at an end of the run, the end frame and the next two (a Savitzky-Golay filter of order 1). A straight rise or fall does not change. A wobble that changes direction on each frame keeps one third of its size, also at the ends. We use 3 frames (37.5 ms) because a token window has a median of 4 frames: a window of 5 frames is larger than most sounds and also removes their rises and falls. The smoothing does not cross a token boundary, so a level held in each sound stays at 0.
- **Jitter** is the RMS of the second difference c[i-1] - 2 c[i] + c[i+1] of the curve in cents, on each 3 consecutive frames of a window that are voiced in both curves. A straight rise or fall has a second difference of 0; a wobble has a large one. More than 1 is more wobble than Kokoro.
- **Glide (median)** and **jitter (median)** use the median of the absolute values in place of the RMS. Kokoro's curve has a heavy tail. On the shared set (with Kokoro's F0 voicing), the rest of its curve in a window has an RMS of 148 cents but a median of 36 cents, and its second difference has an RMS of 182 cents but a median of 17 cents. Most of the largest moves are fast falls at the end of a voiced stretch. Thus the RMS measures follow a few frames, and the median measures follow the typical frame.

A synthetic check (`tests/test_listen_step.py`): Kokoro's curve of probe 0 plus white noise of 20 cents gives a glide of 1.01, a smooth glide of 1.01, a jitter of 1.04 and a jitter (median) of 2.05. On the shared set the same noise gives 1.01, 1.00, 1.03 and 2.63. A curve with half of Kokoro's movement in each window gives 0.5 for all five measures. Thus a wobble does not make the glide much larger: Kokoro moves much more than 20 cents inside a sound. A wobble large enough to add 0.2 to the glide would also put the jitter (median) far above 4.

What the measures show for run 5 (10k to 70k). On the shared set, its glide is 1.07 to 1.19, its smooth glide is within 0.02 of its glide, and its glide (median) is 1.07 to 1.18. Thus it moves 10 to 20 % more than Kokoro inside a sound, on most frames, and this extra movement is a real rise or fall, not a wobble. Its jitter (median) is 1.6 to 2.0 (run 1: 1.2 to 1.5 at the same steps, and 1.10 at 300k): it also has a small wobble, about the size of a white noise of 10 to 15 cents (on the shared set, Kokoro's curve plus 10 cents of white noise has a jitter (median) of 1.72). On probe 0, its glide changes between 0.79 and 1.40 from one step to the next, but its glide (median) stays between 0.96 and 1.06. At 70k, one token window gives 59 % of its squared rest, most of it from one frame: the last voiced frame of the "d" of "reads" is at 53 Hz, where Kokoro is at 85 Hz. Without the 3 windows that have the largest moves, its glide on probe 0 is 1.00. Thus the unstable glide on probe 0 comes from a few fast falls at the edge of a voiced stretch, not from the whole curve.
