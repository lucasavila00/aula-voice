---
name: aula-voice-video
description: Make or change the aula-voice explainer videos in this repository (video/01-how-speech-is-made, video/02-the-body, video/03-the-head, video/04-learning-and-shipping), with the aula method.
---

Follow the aula skill: `video/node_modules/@beff/aula-method/SKILL.md` (with `RULES.md` and `REVIEW.md` next to it). The version in `video/package.json` is the published one (`@beff/aula-method` 0.8.0). This file adds only what is about these videos.

- **Where things are:** four project folders under `video/`, ordered for `aula web` with the `NN-` prefix (the project name drops the prefix):
  - `01-how-speech-is-made/` — pipeline from tokens to wave (current model); probes keep the head as a grey box.
  - `02-the-body/` — tokens → encoder → durations → Expand → frame transformer A → frame transformer B → body input `[192]`.
  - `03-the-head/` — the `convnext-src` head as a concrete machine (current code).
  - `04-learning-and-shipping/` — teacher, training, metrics, weight files.
  Run each command in `video/` as `pnpm aula <command> <folder>` (for example `pnpm aula check 01-how-speech-is-made`, `pnpm aula check 02-the-body`, `pnpm aula check 03-the-head`, `pnpm aula check 04-learning-and-shipping`). Each project has its own `kit.ts`, `notes.md`, `GUIDE.md` and chapter modules. Shared sample curves come from `python -m aula_voice.samples` (`src/aula_voice/samples.py`); WAVs that a project embeds live in that project's `samples/`.
- **Sources:** files of this repository, as paths from `video/`: each project's `notes.md` and the code or docs it names (`../src/aula_voice/…`, `../docs/arch/run-6-arm-23.md`, `../docs/adr/001-run-6-narrator-head.md`, `../docs/model.md`). A paragraph names the files of its claims. The recap has `["recap"]`. The code and docs of `main` are the source of truth. Issue 64 is only the request for the first video.
- **Rules:** each project's `GUIDE.md` adds rules. Read it with the method's `RULES.md`. Use `paragraph` from `@beff/aula-method` (via the kit), not the core `paragraph()` of `@beff/aula`. Each video stands alone in narration, captions and on-screen text: no playlist pointers ("next video", "previous video", "video 2", "later in this series"). The `NN-` folder order is the index; do not repeat it in speech or pictures. Same rule inside one video: no chapter-structure pointers ("next chapter", "earlier in this video", "as we saw in chapter 2", "here is the video in short", "the last chapter left…"). Let each chapter teach its content; open with a content bridge, not by naming the playlist or the chapter list. Keep one deferral only when it is a genuine "we'll get to this later — do not get stuck on it now" that stops a viewer on an unexplained term; otherwise delete the pointer.
- **Rubric, extra items (blocking):** a curve or a token strip that does not come from `curves.json` when the picture claims real data; a sentence that says the viewer hears or listens to a sample; a claim about how a sample sounds that no source measures; a number that differs from that project's `notes.md` or from the cited docs; a cross-video playlist pointer or a within-video chapter-structure pointer in narration or on-screen text (except one genuine "later" deferral that prevents a stuck unexplained term).
- **Step 4, text gate:** none.
- **Step 9, watch gate:** the owner watches in `pnpm aula web .` (or each project) on the pull-request branch, and decides.
