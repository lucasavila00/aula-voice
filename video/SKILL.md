---
name: aula-voice-video
description: Make or change the aula-voice explainer videos in this repository (the folders of video/) with the aula method.
---

Follow the skill `aula-video` of `@beff/aula-method` (`video/node_modules/@beff/aula-method/skills/aula-video/SKILL.md`). This file adds only what is about these videos.

## Where things are

Run each command in `video/`, for example `pnpm aula check` or `pnpm aula preview <folder> --video the-head`. `index.ts` is the series: it lists the videos in order.

| Video | What it shows |
| --- | --- |
| `how-speech-is-made/` | One sentence from letters to sound: tokens, lengths, the three curves, the wave. |
| `the-body/` | Tokens to frames: the text encoder, the duration predictor, expand, and the two frame stacks. |
| `the-head/` | One frame of a vowel through the head, step by step. |
| `learning-and-shipping/` | The teacher, its labels, the training, what stays hard, and the file that aula downloads. |

`shared/` has the code of two or more videos: `look.ts` (the colours, each with one meaning) and `speech.ts` (tokens, curves and waves).

## The data

Every curve, length, wave and value that a picture shows is a real value of the release in `RELEASE` of `src/aula_voice/samples.py`. Do not draw a curve by hand and do not invent a number. A diagram of an idea, such as the average of many falls, may use computed shapes, and its storyboard says so. Run these at the root of the repository to make the files again:

| File | Command |
| --- | --- |
| `shared/curves.json`, `shared/samples/` | `uv run --frozen python -m aula_voice.samples OUT --curves FILE` (it needs `data/kokoro` and `data/rmvpe`). Keep only the samples that a video uses: their `.wav` files, their lines in the `files` of `manifest.json`, and their keys in `curves.json`. |
| `the-body/body.json` | `uv run --frozen python -m aula_voice.body_inside video/the-body/body.json` |
| `the-head/head.json`, `the-head/samples/` | `uv run --frozen python -m aula_voice.head_inside --json video/the-head/head.json --samples video/the-head/samples` |

## Sources

A source is a file of this repository, as a path from `video/`, or a URL. The code and the docs of `main` are the truth. The recap has `["recap"]`.

## Rules

- Each video stands alone. The narration, the captions and the pictures do not point to another video, to another chapter or to outside material ("in the docs", "see the repo").
- The videos show the current model. They have no run numbers, no release names and no research history.
- The narration says which clip plays and what changed in it. It never says how a clip sounds.
- `music: false` in each video.

These rules are blocking in the text review.
