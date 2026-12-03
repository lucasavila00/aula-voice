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

## Expected quality

- Clearly better than tiny-voca: the right accent and timbre, sound up to 12 kHz, no buzz.
- A bit below Kokoro: a little less detail in consonants, and flatter prosody in questions and long sentences.
- The largest risk is a metallic sound from adversarial training of a small head. The plan ([issue #1](https://github.com/lucasavila00/aula-voice/issues/1)) has a fallback.

## The pitch stress test

Probe 0 of the listening page is a pitch stress test: "It runs at twenty-four kilohertz. Kilohertz, not megahertz. The narrator reads every paragraph of the lesson in one breath." It has stressed syllables in numbers and units, a contrast, and a long phrase. Two numbers measure it (`scripts/listen_step.py`). The student speaks the probe on Kokoro's own durations, so its frames are Kokoro's frames. We compare its pitch curve (the pitch and voicing that its head gets) with Kokoro's F0 curve (`/encoder/Reshape_output_0`). A frame is voiced in the measure when its pitch is between 50 and 600 Hz. **Error** is the mean absolute difference in cents on the frames that both curves call voiced. **Glide** measures the "auto-tune" sound, where the pitch holds one level in each sound and then jumps to the next. In each token window, we subtract from each curve its own mean over the frames that are voiced in both (windows with at least 3 such frames). Glide is the RMS of the student's remainder divided by the RMS of Kokoro's. Kokoro is 1. A curve that holds one level in each window and jumps between windows is 0, even when its levels are right. A shift of the whole curve changes the error, but not the glide. Run 1 at 300k has an error of 53 cents and a glide of 0.56: it keeps only about half of Kokoro's movement inside each sound. Its glide stays near 0.55 from 10k to 300k, so more training does not fix it. Runs 1 and 3 learned from pYIN labels, and pYIN on Kokoro's audio has a glide of about 0.78 against Kokoro's F0, so the labels were already flatter. Run 2 (RMVPE labels) is near 0.8. Run 4 (Kokoro's F0 as the label) is 1.22 at 10k. The audio follows the curve: pYIN on run 1's audio is a median of 9 cents from the curve that its head gets.
