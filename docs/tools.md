# Tools

The tools of this repository: the sample player, the video, the release files and the dependencies.

## Compare samples by ear

`uv run python -m aula_voice.play FOLDER` makes a page that plays the audio files (.wav, .mp3, .flac, .ogg) of a folder and its subfolders. It writes `FOLDER/index.html`, serves the folder on 127.0.0.1 from port 8771 (or the next free port), and prints the URL. Use `--port` to start at another port, and `--write-only` to write the page and not serve it. The page has one row for each item and one ▶ button for each variant. Name the files `ITEM--VARIANT.wav`, or put them in subfolders as `VARIANT/ITEM.wav`. A file at the top with no `--` gets a row of its own. A click plays a file, and a second click stops it. The keys 1 to 9 play variant 1 to 9 of the last row. If the folder has a `README.md` or `notes.txt`, the page shows its text above the grid. `--help` gives all the rules.

The grid is on the left half of the page. The player panel is on the right half, and it stays in view when the page scrolls. It shows the views of the last played file, or of the selected files (tick a box, or click a row or column name). Each file gets a waveform and a spectrogram (30 Hz to 12 kHz on a log axis, one fixed dB range for all files), and a pitch (F0, 28 to 600 Hz) curve and a level (RMS) curve that you can turn on and off. All views share one time axis from time 0 and show the whole file. Click on a view to play from that time. Drag a box on a spectrogram: the sound loops over the time span of the box and plays only its band ("cut band" plays all but the band). Escape or "Reset selection" clears the box. The panel has Play/Pause (Space), Stop and the time. With 2 files selected, a difference spectrogram shows B minus A in dB, and the keys A and B switch between the two files at the same time position. The browser computes the views from the audio (`src/aula_voice/web/dsp.js`), only for the files that it shows.

`scripts/render_clips.py CHECKPOINT SET FOLDER --name NAME` makes such a folder: 8 validation texts of George, spoken by a checkpoint on its own timing, pitch and voicing. It runs on the CPU. Run it once for each checkpoint, with the same folder.

The listening page (`python -m aula_voice.listen site`) uses the same player panel. The panel is one shared component in `src/aula_voice/web/` (`dsp.js`, `panel.js`, `panel.css`), with one small script for each page (`listen.js`, `folder.js`). `src/aula_voice/panel.py` writes the HTML of the panel and inlines the files into each page. There is no build step: the files are plain scripts, so a page works from any static server.

## The video "How Speech Is Made"

`video/` holds five aula projects (aula-method `NN-` order): `01-how-speech-is-made/` (pipeline from tokens to wave), `02-the-body/` (Expand and the two frame transformers), `03-the-head/` (`convnext-src` as a concrete machine), `04-learning-and-shipping/` (teacher, training, metrics, weight files), and `05-inside-the-head/` (one frame through the head of release v0.2.12, with real values from `python -m aula_voice.head_inside`). They use release v0.2.0. Pictures in the pipeline video draw real curves from `curves.json`; `python -m aula_voice.samples` makes the curves and WAVs with the pinned checkpoint. Packages are `@beff/aula`, `@beff/aula-cli` and `@beff/aula-method` 0.8.0 in `video/package.json`. From `video/`: `pnpm aula check how-speech-is-made`, `pnpm aula check the-body`, `pnpm aula check the-head`, `pnpm aula check learning-and-shipping`, `pnpm aula check 05-inside-the-head`, `pnpm aula web .`.

## The release files

`uv run --frozen python -m aula_voice.release CHECKPOINT OUT_DIR` writes the files of a release. A release has only the fp32 files: `model.safetensors` (the fp32 weights), `config.json` (the settings to run them) and `model.onnx` (the ONNX graph, for parity checks). It has no f16 files. aula uses the fp32 `model.safetensors`.

## A voice for aula: one release

aula downloads a quantized weight file, not `model.safetensors`. Put it in the same release as the model:

| Asset | Made by |
| --- | --- |
| `model.safetensors`, `config.json`, `model.onnx`, `MODEL_CARD.md` | `aula_voice.release` |
| `aula-voice.avw`, with its `LICENSE` and `NOTICE` | aula's engine `weight-file` (from `model.safetensors` and `config.json`), then `aula_voice.avw2` |
| `SHA256SUMS` | all the files above |

- The release is the source of aula's copy. aula's asset host only mirrors it, and aula's drift check compares the two. Without `aula-voice.avw` in the release, aula's copy has no source.
- The release body gives the SHA-256 and the size of `aula-voice.avw`, and the commands that made it.
- Upload the quantized file to aula's asset host and pin it in aula only after the release has it.

## Dependencies

Each dependency has one version, in the lock file of its tool. Do not install a package outside the lock files.

- Python: `pyproject.toml` and `uv.lock`. Install with `uv sync --locked`, and run with `uv run --frozen`. The groups `cpu` (the default), `gpu` (CUDA 13) and `gpu-cu12` (CUDA 12) hold torch and ONNX Runtime. Use one of them, for example `uv sync --locked --no-default-groups --group gpu --group dev`. The group `pitch` has matplotlib for `docs/arch/plot_metrics.py`. Its torchcrepe and the group `run0` (tiny-voca and dizione) have no user now; they stay because a change of the groups changes the lock of the others.
- Node: `package.json` and `pnpm-lock.yaml`. Install with `pnpm install --frozen-lockfile` (Node 24 or newer). This also installs aula's text code, the npm package `@beff/aula-cli`, for `aula tokens`.
- The test set comes from a clone of aula at a commit SHA (`--aula`).
- GitHub Actions: each `uses:` names a commit SHA, with the version in a comment.

To change a version, edit `pyproject.toml` or `package.json`, then run `uv lock` or `pnpm install`, and commit the lock file.
