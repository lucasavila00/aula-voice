# Guide: The Head

Rules for this video, with the rules of the aula method. A rule here that replaces a rule of the method names it.

1. **One machine.** The video is a walkthrough of the current `convnext-src` head as it exists in `src/aula_voice/model.py` and the exported student config. Every picture is a stage of that machine. No research history, no arms, no runs, no release names, no gating stories — on screen or in narration.
1b. **Define before use.** Restate body / body input / frame transformers A and B briefly so this video stands alone, then define F0, STFT / inverse STFT, trunk, aperiodic, phasor (as "source phase") before use. Do not point at other videos by position.
2. **Real numbers.** Rates, shapes and counts come from `notes.md` (itself from the code). Say spoken numbers as words (Scripts 5). On-screen labels may show digits (`192`, `301`, `300`) as data.
3. **Schematic pictures.** Draw the machine schematically. Do not invent measured sample curves. Mark schematic drawings by form (thin, dashed or faint) when the mark is not measured data.
4. **No sound claims.** Do not say how a sample sounds. Do not write "you hear", "natural", "robotic".
5. **Words.** "ConvNeXt", "STFT", "iSTFT", "F0", "kHz" and "Hz" are in the project lexicon. Test readings with `aula check`.
6. **Shared method.** Follow `video/SKILL.md` and `@beff/aula-method` RULES.md. Use `paragraph` from this kit.
