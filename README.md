# aula-voice

aula-voice is the narrator of [aula](https://github.com/lucasavila00/aula). It is a small text-to-speech model that runs in a web browser. It speaks with one voice: Kokoro v1.0's `bf_emma` (British English).

Kokoro (82M parameters) sounds good, but it is too large to download for each page. aula-voice learns from Kokoro's speech, and it has about 8.5M parameters.

## The rules of the model

- **The same text gives the same audio.** The model has no noise input and does no sampling.
- **The model gives a duration for each token.** aula aligns the words to the sound with these durations.
- **The front end is Kokoro's.** Text becomes phonemes (eSpeak NG `en-gb`), and the phonemes become ids from Kokoro's token table.

## From tokens to sound

The model has two parts: a **body** and a **head**. The body comes from [tiny-voca](https://github.com/n4ze3m/tiny-voca). It finds how long each sound is and how it is said. The head makes the sound.

```
token ids ─► text encoder ─► duration predictor ─► expand to frames
                                                        │
                                            prosody stack ─► pitch, voicing, energy
                                                        │
                                            acoustic stack
                                                        │
                       harmonic source at the pitch ─► head ─► inverse STFT ─► audio
```

**Audio and frames.** The audio is 24 kHz. One frame is 300 samples (12.5 ms).

### The body

1. **Text encoder.** Each token id gets an embedding. Four transformer blocks (192 channels, rotary positions, a convolution in each block) give a state for each token.
2. **Durations.** A small predictor gives the number of frames for each token.
3. **Expand.** Each token state is repeated for each of its frames. Each frame also gets its place inside its token.
4. **Prosody stack.** Two transformer blocks give three values for each frame: the pitch (F0), voiced or not, and the energy.
5. **Acoustic stack.** Five transformer blocks take the frames and the prosody, and give the input of the head.

### The head (`convnext-src`)

The head makes the spectrum of each frame. Then an inverse STFT makes the audio. The window is 600 samples (25 ms), and the hop is 300.

- **The harmonic source.** The model makes a sum of sine waves at the predicted pitch and at each multiple of it, up to 5 kHz. Each harmonic starts at a fixed phase from a seeded table. The head gets the STFT of this source as an input.
- **The trunk.** Eight ConvNeXt blocks (256 channels) read the acoustic stack and the source. For each frequency bin, the trunk gives a magnitude and a phase change.
- **The voiced part.** The phase of each bin is the phase of the source plus the trunk's phase change. Thus each harmonic follows the pitch from frame to frame, and the trunk learns only a small, smooth change.
- **The noise part.** The trunk also gives the magnitude of an aperiodic part: breath, /s/, /t/ and the noise between harmonics. Its phase comes from a fixed table, not from random noise.
- **The output.** The sum of the two parts goes through the inverse STFT. The inverse STFT is part of the model, so the ONNX graph and aula's Rust engine give the full audio.

### Why a source

A small head cannot learn the phase of each bin well. Without a source, the harmonics were not coherent, and the voice had a buzz or a twang. The source gives the right phase, and the head only changes it. The fixed phase tables keep the output the same on each run.

## Training

The model learns from Kokoro. Kokoro speaks a large set of texts. We keep its audio, its durations, its own pitch curve (from inside its graph), the voicing (from the phonemes) and the energy.

- **The body** learns the durations, the pitch, the voicing and the energy from these labels.
- **The head** learns to make Kokoro's audio. In training, it gets Kokoro's prosody. The losses compare the spectrum and the phase of the two audio signals at a number of sizes.
- **Adversarial training** starts after the first steps. Critics (period and spectrogram networks) learn to tell Kokoro's audio from ours, and the model learns to make audio that the critics cannot tell apart.
- **Fine-tunes.** A release often continues an earlier model with one change, for example a new head window.

The runs use bf16 on a rented RTX 4090. Short tests use fp16 on an RTX 2070.

## Releases

A [GitHub release](https://github.com/lucasavila00/aula-voice/releases) holds the model: the weights, `config.json`, an ONNX reference graph and a model card. The model card gives the recipe, the data, the licenses, the checks and the SHA-256 of each file. aula pins one release by its URL and SHA-256 values.

## More

- [The listening page](https://lucasavila00.github.io/aula-voice/): the probe texts, spoken by each model.
- [The issues](https://github.com/lucasavila00/aula-voice/issues): the open work and the plan.
- [docs/model.md](./docs/model.md): the details of the model and the labels.
- [docs/tools.md](./docs/tools.md): the sample player, the video, the f16 files and the dependencies.
- [AGENTS.md](./AGENTS.md): the rules for the agents that work here.

## License

The code is Apache-2.0 ([LICENSE](./LICENSE)). The training code starts from [tiny-voca](https://github.com/n4ze3m/tiny-voca) (Apache-2.0); its notice is in `NOTICE`. The model learns from speech made by [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (Apache-2.0).
