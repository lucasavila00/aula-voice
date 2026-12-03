# The model

The student keeps tiny-voca's acoustic model and replaces its sound head. The research and the choice are in [aula#405](https://github.com/lucasavila00/aula/issues/405).

| Part | Choice | Parameters |
| --- | --- | --- |
| Text encoder, duration predictor, frame transformers A and B, pitch, voicing, energy | tiny-voca, unchanged (192 channels) | about 4.5M |
| Head | 8 ConvNeXt blocks (256 channels, 768 inside), then magnitude and phase, then an inverse STFT. Its input is the output of frame transformer B, with the predicted pitch, voicing and energy | about 4M |
| Total | | about 8.5M |

- **Audio:** 24 kHz, Kokoro's rate. The hop is 300 samples and the window is 1,200. One Kokoro duration frame (600 samples) is exactly two student frames, so Kokoro's durations are whole-number labels.
- **Voice:** one, `bf_emma`. The voice input stays, so another Kokoro voice can be added later.
- **Front end:** Kokoro's own: misaki's British G2P with eSpeak NG `en-gb` for unknown words (in aula's engine, byte-equal to Python misaki 0.9.4), then Kokoro's token table. Stress marks and punctuation are tokens with durations.
- **No noise input:** the same text gives the same audio.
- **Size:** about 34 MB at fp32 and about 17 MB at fp16. aula ships fp16.
- **Export:** one ONNX graph (opset 17) with tiny-voca's inputs and outputs: token ids, voice and speed in; `audio` and `durations` out. ONNX has no inverse STFT operator, so the graph does it as a transposed convolution with fixed weights, divided by the window sum.

## The head choice

`aula_voice.train --head source-filter` puts tiny-voca's own head (about 26,000 parameters, `src/aula_voice/source_filter.py`) in place of the ConvNeXt head. All else stays the same. It is for run 3 ([issue #45](https://github.com/lucasavila00/aula-voice/issues/45)): a test of whether the ConvNeXt head is better. That head has a noise branch. In training, the noise is random, as in tiny-voca. In eval mode, the noise is a fixed signal (a generator with seed 0), so the same tokens give the same audio. It has no ONNX export.

## The pitch labels

Runs 0 to 3 learn pitch and voicing from a pitch tracker (pYIN or RMVPE) on Kokoro's audio. Training corrects the tracker's errors in three ways: an outlier test with interpolation (`continuous_pitch`), a weight of 0.1 on the voiced frames that fail the test, and the rule "a vowel is voiced".

Run 4 ([issue #63](https://github.com/lucasavila00/aula-voice/issues/63)) learns them from Kokoro's own F0 curve. This curve is an extra output of the pinned Kokoro graph (`src/aula_voice/data/kokoro.py`). The weights do not change, and the audio stays the same bytes. The curve has one value for each 300 samples, so it is on the student's frames. A frame is voiced when its F0 is above 10 Hz, the threshold of Kokoro's sine source. With this threshold, only pauses are unvoiced: Kokoro keeps its sine source on in unvoiced consonants, and its decoder makes them noisy. Make such a set with `python -m aula_voice.data build --pitch-tracker kokoro`, and train on it with `aula_voice.train --pitch-labels kokoro`. That option has none of the three corrections. Every voiced frame counts fully, at its own value. The unvoiced frames (the pauses) keep the interpolated fill at a weight of 0.1, as in all runs. The model has no vowel rule (`Config.voiced_vowels` is off), so its release `config.json` has an empty `vowel_ids`.

Run 5 ([issue #69](https://github.com/lucasavila00/aula-voice/issues/69)) keeps Kokoro's pitch, but its voicing comes from the phonemes (`src/aula_voice/data/phonevoice.py`). Kokoro's duration windows are one token late: the window of token i holds the sound of token i + 1 ([issue #70](https://github.com/lucasavila00/aula-voice/issues/70)). A frame is voiced when the sound in its window is a voiced phoneme (a pause takes the nearest sound, a stress mark the next one, a length mark the one before), its log RMS energy is at least -5.5, and Kokoro's F0 is above 10 Hz. Unvoiced consonants are then unvoiced, and vowels stay voiced. Make the set from a Kokoro-F0 set with `python -m aula_voice.data phonevoice`, and train on it with `--pitch-labels kokoro`, as run 4.

## Expected quality

- Clearly better than tiny-voca: the right accent and timbre, sound up to 12 kHz, no buzz.
- A bit below Kokoro: a little less detail in consonants, and flatter prosody in questions and long sentences.
- The largest risk is a metallic sound from adversarial training of a small head. The plan ([issue #1](https://github.com/lucasavila00/aula-voice/issues/1)) has a fallback.
