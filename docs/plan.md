# Plan

Distill Kokoro v1.0's voice `bf_emma` into a small model that runs in the browser as an aula narrator. Research and architecture: [aula#405](https://github.com/lucasavila00/aula/issues/405). The survey of existing models: [aula#404](https://github.com/lucasavila00/aula/issues/404). The plan was first written as [aula#413](https://github.com/lucasavila00/aula/issues/413).

## Goal

A narrator with a voice close to Kokoro `bf_emma`:
- about 17 MB to download (fp16);
- at least 5× real time on one WebAssembly thread;
- the same audio and word times on each run;
- per-token durations, so aula's word timing (`alignWords`) works unchanged.

## Architecture (fixed)

See [model.md](./model.md).

## Where the work lives

- **Training code:** this repository (Apache-2.0). It starts from tiny-voca's training code (Apache-2.0, with its NOTICE) and adds the head, the data script and the export. aula's rule is that JS and TS live only in `packages/`, `projects/` and `examples/`, and the training code is Python, so it lives here, not in aula.
- **Weights:** a GitHub release of this repository, pinned by URL and SHA-256 in aula, like tiny-voca's pin today.
- **The narrator:** in aula, as a new entry in `NARRATORS` (`packages/aula-app/src/narrator/options.ts` in aula) and a narrator in `@beff/aula-narration`, with a Node backend so `same-times.test.ts` covers it.

## Compute

- **Local RTX 2070 (8 GB, no rental cost):** for all development and the cheap steps. That covers the model code and the speed check, the data generation with Kokoro (step 2), run 0 (tiny-voca's 4.5M model trains well in 8 GB), and short smoke runs of the new head (a few thousand steps, to check that the loss goes down and that the export works). Use fp16 mixed precision: the 2070 has fp16 tensor cores but no bf16.
- **Rented RTX 4090 (RunPod, about $0.34–0.89 an hour):** only for the long run of the new head (step 4, 200,000–300,000 steps), and for a second long run if the first one is unstable. The budget is $50 of rented GPU. Write each run's cost in its report, and stop and report if the budget runs out before the gate.

## Steps

Each step ends with a short report as a comment on this issue.

1. **Speed check (free, on this Mac).** Write the model in this repository, export it with random weights, and time it on one WebAssembly thread in Chrome, with the narration of one chapter of `projects/`. Gate: at least 5× real time. If it is slower, reduce the head (fewer ConvNeXt blocks or 192 channels) until it passes, and write down the change.
2. **Data script, on the RTX 2070.** Make about 25 h of `bf_emma` speech with Kokoro v1.0 (the pin in aula), about 20,000 clips of 2–15 s.
   - Text: Common Voice sentences (CC0), LibriTTS-R transcripts (CC BY 4.0), and aula-style sentences: numbers, units, dates, code names, math in words, short headings, and paragraphs of two to four sentences. 10% of the clips are at speed 0.9, the speed of headings.
   - Labels: Kokoro's token ids and its `pred_dur` doubled for the student frame. Pitch, voicing and energy come from tiny-voca's `annotate`.
   - Remove clips with more than 15% Whisper word error rate.
   - Keep the real cues of `projects/` out of the training text: they are the test set.
3. **Run 0 (control), on the RTX 2070.** Train tiny-voca unchanged on the new data. This proves the data and gives the baseline for listening.
4. **Run 1 (the pick).** Smoke-test it on the RTX 2070 first, then do the long run on a rented RTX 4090. Train the new head with tiny-voca's two phases (spectral losses, then adversarial), its discriminators, and an added mel loss, for 200,000–300,000 steps. If training is unstable, train the head alone on real mel spectrograms first, then train both together.
5. **Gate.** A blind A/B listening test on the real cues of `projects/`: tiny-voca M2, run 0, run 1 and Kokoro `bf_emma`. Also Whisper word error rate, the speed on one WebAssembly thread, and the size at fp16. Pass: run 1 is clearly better than tiny-voca M2 in the blind test, its word error rate is at most 2%, and it is at least 5× real time. The owner listens and confirms the pass.
6. **Release.** Export fp16 ONNX and publish it as a release of this repository, with a model card: "trained on speech from Kokoro-82M (Apache-2.0)", with the data sources and their licenses.
7. **Narrator in aula.** One PR that adds the narrator (Pages and `aula web`), its pin, its Node backend, the same-times test, and the docs. Then decide its place in the per-build default order.

## Not in this plan

- More than one voice.
- int8 (it can add noise in a waveform head; it needs its own listening test later).
- Replacing Kokoro: Kokoro stays a narrator.
