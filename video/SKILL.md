---
name: aula-voice-video
description: Make or change the aula video "How Speech Is Made" in this repository (video/how-speech-is-made), with the aula method.
---

Follow the aula skill: `video/node_modules/@beff/aula-method/SKILL.md` (with `RULES.md` and `REVIEW.md` next to it). The version in `video/package.json` is the published one. This file adds only what is about this video.

- **Where things are:** the project is `video/how-speech-is-made/`. Run each command in `video/` as `pnpm aula <command> how-speech-is-made`. The kit is `how-speech-is-made/kit.ts`: the palette, the theme, the reader of the data and the drawings of the recurring objects. The data is `how-speech-is-made/curves.json`, made by `python -m aula_voice.samples` (`src/aula_voice/samples.py`). The kit and the data are not edited in a chapter.
- **Sources:** the files of this repository, as paths from `video/`: `how-speech-is-made/notes.md` (the claims and the numbers, with the code that gives each one) and the code it names (`../src/aula_voice/model.py` and the others). A paragraph names the files of its claims. The recap has `["recap"]`. The code of `main` is the source of truth. Issue 64 is only the request.
- **Rules:** the project guide `how-speech-is-made/GUIDE.md` adds rules. Read it with the method's `RULES.md`.
- **Rubric, extra items (blocking):** a curve or a token strip that does not come from `curves.json` (a made-up curve is a defect); a sentence that says the viewer hears or listens to a sample (the video has no audio); a claim about how a sample sounds that no source measures; a number that differs from `notes.md`.
- **Step 4, text gate:** none.
- **Step 9, watch gate:** the owner watches the video in `pnpm aula web how-speech-is-made` on the branch of the pull request, and decides.
