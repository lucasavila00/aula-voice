# Repository instructions

[README.md](./README.md) says what this repository is. [Issue #1](https://github.com/lucasavila00/aula-voice/issues/1) is the plan: read it before any work. [docs/model.md](./docs/model.md) is the model.

This repository trains a narrator for [aula](https://github.com/lucasavila00/aula). aula's own rules are in its `AGENTS.md`; the ones that matter here are repeated below.

## Work

- Follow the plan's steps in order. Each step ends with a short report as a comment on issue #1: what was done, the numbers, the cost, and what is next.
- A gate in the plan is a stop: report, and wait for the owner's decision before the next step.
- Write issues, PRs, commits and docs in STE100: short sentences, plain words, for a reader who does not know the conversation.
- Push over SSH: `git push git@github.com:lucasavila00/aula-voice.git HEAD:<branch>`.
- Work on a branch and open a PR. Only the owner merges. Never push to `main`, never force-push `main`, never run `gh pr merge`.
- Commit and PR attribution: end commit messages with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`, and PR descriptions with `🤖 Generated with [Claude Code](https://claude.com/claude-code)`.

## Compute

- **The owner's RTX 2070 (8 GB):** development, data generation, run 0 and short smoke runs. Use fp16 mixed precision (no bf16 on this card).
- **A rented RTX 4090 (RunPod):** only the long training runs. The budget is in issue #1. Write each run's cost in its report. Stop and report before the budget runs out.
- Never rent hardware or spend money without the owner's go for that step.

## Files

- Never commit audio, datasets, checkpoints or model weights. They go in the ignored folders (`data/`, `runs/`, `checkpoints/`, `exports/`) or in a GitHub release.
- A release holds the exported model, pinned in aula by URL and SHA-256, with a model card.
- Python code uses [uv](https://docs.astral.sh/uv/) (`pyproject.toml` and `uv.lock`), as aula's narration code does.

## Rules of the model

- The output must be the same on every run: no noise input, no sampling.
- The model gives a duration for each token. aula aligns words to sounds with these durations.
- The front end is Kokoro's: eSpeak NG `en-gb` phonemes and Kokoro's token table.
- Keep the licenses: tiny-voca's notice in `NOTICE`, and the data sources and their licenses in the model card.
