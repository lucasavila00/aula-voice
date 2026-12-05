# Repository instructions

[README.md](./README.md) says what this repository is. [Issue #1](https://github.com/lucasavila00/aula-voice/issues/1) is the plan (closed: it keeps the goal and the decisions). The work is in one open issue for each part; read the issue of your part before any work. [docs/model.md](./docs/model.md) is the model.

This repository trains a narrator for [aula](https://github.com/lucasavila00/aula). aula's own rules are in its `AGENTS.md`; the ones that matter here are repeated below.

## Work

- Follow the plan's steps in order. Each step ends with a short report as a comment on the issue of that part: what was done, the numbers, the cost, and what is next.
- A gate in the plan is a stop: report, and wait for the owner's decision before the next step.
- Write issues, PRs, commits and docs in STE100: short sentences, plain words, for a reader who does not know the conversation.
- Push over SSH: `git push git@github.com:lucasavila00/aula-voice.git HEAD:<branch>`.
- Work on a branch and open a PR. Only the owner merges. Never push to `main`, never run `gh pr merge`.
- Open a draft PR against `main` at the start of the work, with a first commit. Then commit and push at reasonable checkpoints (a working piece, a passing test set, a result), not after every small edit.
- Push normally. Never force-push, on any branch. Never rebase: to update a branch, merge its base (`git merge origin/main`). The owner squash-merges PRs.
- Tests run in CI (`.github/workflows/ci.yml`). Run them locally only to debug. A PR is ready for review when its CI is green.
- Every job (data, training, evaluation) must resume after a stop at any moment, from what it stored. Colab sessions can stop.
- Long work (runs, sweeps, data, training) goes to background agents. One coordinating session briefs them, relays their results and talks with the owner.
- Commit and PR attribution: end commit messages with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`, and PR descriptions with `🤖 Generated with [Claude Code](https://claude.com/claude-code)`.

## Compute

- **Google Colab (the owner's credits):** the training: the smoke runs, run 0 and run 1. The owner's desktop makes the data. Drive it from the terminal with the [Colab CLI](https://github.com/googlecolab/google-colab-cli), through `scripts/colab_job.py` (it makes the session, installs the repository, runs the job detached, copies its files to and from Google Drive with rclone (remote `aula-drive:aula-voice`), and writes the compute units of each job to `runs/colab/ledger.jsonl`). The job status goes to issue #10 (`status --post`). If a session stops, `start <job>` resumes it in a new session from Drive. The default GPU is the L4 (the owner's pick: bf16, about 2.3 units an hour); `--gpu` picks another. The data and the checkpoints live on Google Drive, and training resumes from its checkpoints. Write each job's cost in compute units in its report.
- **The owner's go for each run:** start no paid Colab session (data, smoke run, run 0, run 1) without it. Never stop or change a Colab session that you did not make.
- **The owner's RTX 2070 (8 GB):** development, tests and short local checks only. Use fp16 mixed precision there (no bf16 on this card).
- **A rented RTX 4090 (RunPod) is the fallback** if Colab does not work. The budget is $50. Stop and report before it runs out.
- Never rent hardware or spend money without the owner's go for that step.

## Videos

- Explainer videos live under `video/`. Follow `video/SKILL.md` (aula-method plus this repo's extras).
- No playlist pointers across videos, and no within-video chapter-structure pointers in narration, captions or on-screen text ("next chapter", "earlier in this video", "as we saw in chapter 2"). Open each chapter by content. Keep one "we'll get to this later" only when it stops a viewer on an unexplained term. No external-material pointers ("in the docs", "→ docs", "see the repo"): delete them; do not relocate or apologize for what the video skips.


## Files

- Never commit audio, datasets, checkpoints or model weights. They go in the ignored folders (`data/`, `runs/`, `checkpoints/`, `exports/`) or in a GitHub release.
- Exception: the listening samples and their metrics in `listen/` are committed, so the page survives the deletion of checkpoints.
- Exception: the speech samples of the explainer videos are committed under `video/01-how-speech-is-made/samples/` and `video/04-learning-and-shipping/samples/` (about 1.7 MB + teacher copies), with their SHA-256 in `manifest.json`: an `embed` plays a file of the project folder, so the clips must travel with the video. `tests/test_video_samples.py` checks them. `python -m aula_voice.samples` makes the same files.
- A release holds the exported model, pinned in aula by URL and SHA-256, with a model card.
- Python code uses [uv](https://docs.astral.sh/uv/) (`pyproject.toml` and `uv.lock`), as aula's narration code does.

## Rules of the model

- The output must be the same on every run: no noise input, no sampling.
- The model gives a duration for each token. aula aligns words to sounds with these durations.
- The front end is Kokoro's: eSpeak NG `en-gb` phonemes and Kokoro's token table.
- Keep the licenses: tiny-voca's notice in `NOTICE`, and the data sources and their licenses in the model card.
