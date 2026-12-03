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

Below the grid, the page shows the views of the last played file, or of the selected files (tick a box, or click a row or column name). Each file gets a waveform and a spectrogram (30 Hz to 12 kHz on a log axis, one fixed dB range for all files), and a pitch (F0, 28 to 600 Hz) curve and a level (RMS) curve that you can turn on and off. All views share one time axis from time 0: zoom with the wheel, and click or drag on a view to play from that time. With 2 files selected, a difference spectrogram shows B minus A in dB, and the keys A and B switch between the two files at the same time position. The browser computes the views from the audio (`src/aula_voice/play_dsp.js`), only for the files that it shows.

## Dependencies

Each dependency has one version, in the lock file of its tool. Do not install a package outside the lock files.

- Python: `pyproject.toml` and `uv.lock`. Install with `uv sync --locked`, and run with `uv run --frozen`. The groups `cpu` (the default), `gpu` (CUDA 13) and `gpu-cu12` (CUDA 12) hold torch and ONNX Runtime. Use one of them, for example `uv sync --locked --no-default-groups --group gpu --group dev`. The groups `pitch` and `run0` hold the tools of one script each.
- Node: `package.json` and `pnpm-lock.yaml`. Install with `pnpm install --frozen-lockfile` (Node 24 or newer). This also installs aula's text code, the npm package `@beff/aula-cli`, for `aula tokens`.
- The test set comes from a clone of aula at a commit SHA (`--aula`).
- GitHub Actions: each `uses:` names a commit SHA, with the version in a comment.

To change a version, edit `pyproject.toml` or `package.json`, then run `uv lock` or `pnpm install`, and commit the lock file.

## License

The code is Apache-2.0 ([LICENSE](./LICENSE)). The training code starts from [tiny-voca](https://github.com/n4ze3m/tiny-voca) (Apache-2.0), and its notice will be kept in `NOTICE`. The model is trained on speech from [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (Apache-2.0).
