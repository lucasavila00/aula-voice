# aula-voice

The text-to-speech model of [aula](https://github.com/lucasavila00/aula)'s narrator. It speaks with one voice, Kokoro v1.0's `bf_emma`, and it learns from Kokoro's speech. It has 8.5M parameters and runs in a web browser.

## Inputs and outputs

- **In:** token ids (Kokoro's phonemes and token table), a voice id and a speed.
- **Out:** the audio, and the number of frames for each token. One frame is 12.5 ms. The English voice, George, and the Spanish voice, Jorge (with the "sh" of Buenos Aires), have 48 kHz (600 samples a frame). The Portuguese voice has 24 kHz (300 samples).
- The same input gives the same audio. A voice may sample, but its noise is a function of the text.

## The model

```
token ids + voice
   │
   ▼
text encoder ─────────────► duration predictor ──► frames per token
   │                                                    │
   └──────────────► expand to frames ◄──────────────────┘
                          │
                          ▼
                    prosody stack ──► pitch, voicing, energy
                          │                  │
                          ▼                  │
                    acoustic stack ◄─────────┤
                          │                  │
                          ▼                  ▼
                        head ◄──── harmonic source at the pitch
                          │
                          ▼
                   inverse STFT ──► audio
```

The body (the text encoder, the predictors and the two frame stacks) comes from [tiny-voca](https://github.com/n4ze3m/tiny-voca). The head is new.

### Tokens

1. **Embedding.** Each token id and the voice id get a vector of 192 values. The two are added.
2. **Text encoder.** Four transformer blocks. Each block has attention with rotary positions (4 heads), then a depthwise convolution (kernel 7) and a feed-forward layer (640, GELU).
3. **Duration predictor.** Two convolutions (kernel 3, 128 channels) give log(1 + frames) for each token. The model rounds it, divides it by the speed, and gives each token at least one frame.

### Frames

4. **Expand.** Each token state is repeated once for each of its frames. Each frame also gets its place in its token (start, end and token length) and the voice.
5. **Prosody stack.** Two transformer blocks. A linear layer gives three values for each frame: log F0, a voicing logit and the log energy. The model clamps the pitch and the energy, and the voicing becomes 0 or 1.
6. **Acoustic stack.** Five transformer blocks. The input is the state of the prosody stack plus a projection of the three prosody values.

### The head (`convnext-src`)

The head makes a spectrum for each frame: 301 frequency bins, for a window of 600 samples (25 ms) and a hop of 300.

7. **The harmonic source.** A sum of cosines at F0 and at each multiple of F0, up to 2.5 kHz, at equal levels. Each harmonic starts at a fixed phase from a seeded hash table. The model takes the STFT of the source, with the same window and hop as the output.
8. **The input.** A convolution (kernel 7) reads the acoustic stack and the three prosody values and gives 256 channels. A linear layer reads the source STFT (the log magnitude, and the cosine and sine of the phase, of each bin) and adds its output.
9. **The trunk.** Eight ConvNeXt blocks (256 channels, 768 inside, kernel 7).
10. **The output.** A linear layer gives three values for each bin:
    - a log magnitude and a phase for the **voiced part**. The phase of the bin is the phase of the source plus this phase. So each harmonic follows the pitch from frame to frame, and the trunk adds only a small change. Above 2.5 kHz there is no source, and the trunk sets the phase.
    - a log magnitude for the **aperiodic part**: breath, /s/, /t/ and the noise between harmonics. It multiplies the STFT of a fixed noise in time: sample n is a hash of n, so the noise is the same on every run. With `Config.unvoiced_noise` (the George voice: 4 kHz), the bins above that frequency in an unvoiced frame are this noise only. With `Config.breath_noise`, all the bins of a breath are this noise.
11. **Inverse STFT.** The sum of the two parts goes through an inverse FFT, a Hann window and overlap-add. The inverse STFT is part of the model, so the model gives audio, not a spectrogram.

The source and the inverse STFT run in float32 (the running phase of F0 in float64).

### Parameters

| Part | Parameters |
| --- | ---: |
| Embeddings | 34,368 |
| Text encoder | 1,588,864 |
| Duration predictor | 123,777 |
| Expand, prosody head and projection | 2,307 |
| Prosody stack | 794,624 |
| Acoustic stack | 1,985,984 |
| Head | 3,990,663 |
| **Total** | **8,520,587** |

## Training

A voice trains in two phases:

| | Pretraining | Alignment |
| --- | --- | --- |
| What the voice learns | To speak: the sound, the pronunciation, the rhythm and the melody. It can then say a sentence in many ways, as the teacher does | Which of its own ways to prefer |
| From what | The recordings of the teacher | Its own takes of each sentence, and then new recordings of the teacher |
| What trains | All the networks | The networks of the pitch and of the lengths. The sound part stays as it is |
| Command | `python -m aula_voice.pretrain`, then the steps of the [recipe](./docs/model.md#pretraining) | `python -m aula_voice.align`, in three runs: the liveliest takes, the same takes with an error of the levels, then the melodies of the teacher ([docs](./docs/model.md#alignment)) |

George and Jorge, the Spanish voice, have both phases. The Portuguese voice has only the pretraining.

Training runs on a rented RTX 4090 (RunPod). The data sets and the checkpoints are on Cloudflare R2. A run resumes from its last checkpoint after a stop.

## More

- [The explainer videos](https://lucasavila00.github.io/aula-voice/): how the model makes speech.
- [docs/model.md](./docs/model.md): the details of the model and the labels.
- The [releases](https://github.com/lucasavila00/aula-voice/releases).
- The model file for aula: aula serves it from its asset host, `https://aula.lucasavila.com/aula-voice/models/<family>/<sha256>/<file>` (Cloudflare R2). The `models-avw-*` releases keep each float32 file. `python -m aula_voice.avw2` writes the quantized file that aula downloads now (f16 for the parts that decide the pitch and the rhythm, int8 for the other matrices: [docs/tools.md](docs/tools.md#a-voice-for-aula-one-release)).
- [docs/g2p.md](./docs/g2p.md): the neural G2P, from text to phonemes.
- [docs/tools.md](./docs/tools.md): the tools of this repository.

## License

The code is Apache-2.0 ([LICENSE](./LICENSE)). The training code starts from [tiny-voca](https://github.com/n4ze3m/tiny-voca) (Apache-2.0); its notice is in `NOTICE`. The model learns from speech made by [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (Apache-2.0). A new data set (issue #143, not yet in a release) is spoken by [Ming-3.0-tts-0.5B](https://huggingface.co/inclusionAI/Ming-3.0-tts-0.5B) (MIT) with its built-in voice `UK_George`, and aligned with [wav2vec2-xlsr-53-espeak-cv-ft](https://huggingface.co/facebook/wav2vec2-xlsr-53-espeak-cv-ft) (Apache-2.0). A model trained on it must name both sources in its model card.
