# aula-voice

A small text-to-speech model for [aula](https://github.com/lucasavila00/aula): Kokoro v1.0's voice `bf_emma`, distilled into a model of about 8.5M parameters that runs in a web browser.

aula narrates its videos in the browser. Kokoro (82M parameters, about 330 MB) sounds good but takes long to download. tiny-voca (4.5M parameters) is small, but its voices are poor. This repository trains a student model with tiny-voca's body and a better sound head, on speech that Kokoro makes.

- [The plan](https://github.com/lucasavila00/aula-voice/issues/1) (issue #1): the goal, the data, the compute, and the decisions. Each part of the work has its own open issue.
- [Agents](./AGENTS.md): the rules for the agents that work here.
- [Listen to the training runs](https://lucasavila00.github.io/aula-voice/): probe texts spoken by run 0, run 1 and Kokoro at each 10k steps, and the loss charts (made by `aula_voice.listen` from `listen/`).
  All steps of the page are spoken from the same token ids, in `listen/probe-tokens.json`. A change of the aula pin does not change these ids. If the probe ids must change, make all steps of the page again in the same PR.
- The research and the decision: [aula#405](https://github.com/lucasavila00/aula/issues/405) and [aula#413](https://github.com/lucasavila00/aula/issues/413).

## Status

Nothing is trained yet. The work is tracked in this repository's issues.

## Compare samples by ear

`uv run python -m aula_voice.play FOLDER` makes a page that plays the audio files (.wav, .mp3, .flac, .ogg) of a folder and its subfolders. It writes `FOLDER/index.html`, serves the folder on 127.0.0.1 from port 8771 (or the next free port), and prints the URL. Use `--port` to start at another port, and `--write-only` to write the page and not serve it. The page has one row for each item and one ▶ button for each variant. Name the files `ITEM--VARIANT.wav`, or put them in subfolders as `VARIANT/ITEM.wav`. A file at the top with no `--` gets a row of its own. A click plays a file, and a second click stops it. The keys 1 to 9 play variant 1 to 9 of the last row. If the folder has a `README.md` or `notes.txt`, the page shows its text above the grid. `--help` gives all the rules.

The grid is on the left half of the page. The player panel is on the right half, and it stays in view when the page scrolls. It shows the views of the last played file, or of the selected files (tick a box, or click a row or column name). Each file gets a waveform and a spectrogram (30 Hz to 12 kHz on a log axis, one fixed dB range for all files), and a pitch (F0, 28 to 600 Hz) curve and a level (RMS) curve that you can turn on and off. All views share one time axis from time 0 and show the whole file. Click on a view to play from that time. Drag a box on a spectrogram: the sound loops over the time span of the box and plays only its band ("cut band" plays all but the band). Escape or "Reset selection" clears the box. The panel has Play/Pause (Space), Stop and the time. With 2 files selected, a difference spectrogram shows B minus A in dB, and the keys A and B switch between the two files at the same time position. The browser computes the views from the audio (`src/aula_voice/web/dsp.js`), only for the files that it shows.

The listening page (`python -m aula_voice.listen site`) uses the same player panel. The panel is one shared component in `src/aula_voice/web/` (`dsp.js`, `panel.js`, `panel.css`), with one small script for each page (`listen.js`, `folder.js`). `src/aula_voice/panel.py` writes the HTML of the panel and inlines the files into each page. There is no build step: the files are plain scripts, so a page works from any static server.

## The video "How Speech Is Made"

`video/` is an aula project folder (`video/01-how-speech-is-made/`) that explains how the model makes speech: the lengths of the sounds, then the pitch, voicing and energy of each frame, then the head that makes the wave. The pictures draw the real curves of short samples in which one part changes. The data is `video/01-how-speech-is-made/curves.json`. `python -m aula_voice.samples` makes it, and the audio files of the samples, with the release checkpoint (pinned by SHA-256) and the same bytes each run. The chapters play those samples with `embed`. The video uses the published packages `@beff/aula`, `@beff/aula-cli` and `@beff/aula-method`, in `video/package.json`. Run its commands in `video/`: `pnpm aula check how-speech-is-made`, `pnpm aula web how-speech-is-made`.

## f16 weights (lossy, for a decision)

The release holds only the fp32 master weights, and aula's engine keeps exact fp32 weights ([aula#433](https://github.com/lucasavila00/aula/issues/433) is on hold: a quantized model is not byte-identical with fp32). aula's engine already reads a weight file with the dtype `f16` and widens each value to float32. This repository can make the f16 files and the samples to judge them. Nothing here changes a release or aula's pin.

- `uv run --frozen python -m aula_voice.f16 RELEASE_DIR OUT_DIR` writes two f16 formats of a release folder, each with an ONNX reference whose float32 weights are exactly the dequantized values (for a byte-parity check against the engine, as #433 asks): `model.f16.safetensors` (every tensor in float16) and `model.f16-text-fp32.safetensors` (the token and voice tables, the text encoder and the duration predictor stay float32).
- `uv run --frozen python scripts/f16_samples.py RELEASE_DIR OUT_DIR --aula ../aula` speaks the probes of the listening page and every cue of aula's `projects/` with fp32, f16 and f16-text-fp32, and writes the folders `1-fp32`, `2-f16` and `3-f16-text-fp32`, with `README.md` and `report.json` (SNR, durations, sample counts of each text). Play it with `uv run python -m aula_voice.play OUT_DIR`: tick the fp32 and f16 files of a row, then A and B switch between them and the difference spectrogram shows the change.

## Dependencies

Each dependency has one version, in the lock file of its tool. Do not install a package outside the lock files.

- Python: `pyproject.toml` and `uv.lock`. Install with `uv sync --locked`, and run with `uv run --frozen`. The groups `cpu` (the default), `gpu` (CUDA 13) and `gpu-cu12` (CUDA 12) hold torch and ONNX Runtime. Use one of them, for example `uv sync --locked --no-default-groups --group gpu --group dev`. The groups `pitch` and `run0` hold the tools of one script each.
- Node: `package.json` and `pnpm-lock.yaml`. Install with `pnpm install --frozen-lockfile` (Node 24 or newer). This also installs aula's text code, the npm package `@beff/aula-cli`, for `aula tokens`.
- The test set comes from a clone of aula at a commit SHA (`--aula`).
- GitHub Actions: each `uses:` names a commit SHA, with the version in a comment.

To change a version, edit `pyproject.toml` or `package.json`, then run `uv lock` or `pnpm install`, and commit the lock file.

## License

The code is Apache-2.0 ([LICENSE](./LICENSE)). The training code starts from [tiny-voca](https://github.com/n4ze3m/tiny-voca) (Apache-2.0), and its notice will be kept in `NOTICE`. The model is trained on speech from [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (Apache-2.0).
