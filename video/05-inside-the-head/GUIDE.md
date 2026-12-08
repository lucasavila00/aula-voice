# Guide: Inside the Head

Rules for this video, with the rules of the aula method. A rule here that replaces a rule of the method names it.

1. **One frame, real values.** The video follows frame 66 of "At about eight steps a second." through the head of release v0.2.12 (`src/aula_voice/model.py`). Every curve, column, arrow and wave that claims to be data comes from `head.json` (written by `python -m aula_voice.head_inside`). Do not draw invented curves. A drawing that is only structure (a box, an arrow between stages, a bracket) is grey.
2. **Real numbers.** Rates, shapes, counts and values come from `notes.md` (itself from the code and `head.json`). Say spoken numbers as words (Scripts 5). On-screen labels may show digits (`256`, `301`, `203 Hz`) as data.
3. **No history.** No arms, runs, releases, issues or earlier designs, on screen or in narration. A comparison with another window size says only what the window holds.
4. **No sound claims.** Do not say how a clip sounds. Say which clip plays. Do not write "you hear", "natural", "robotic", "hiss".
5. **Stand alone.** Define body, F0, STFT, bin, phasor, trunk and aperiodic at first use. No pointers to other videos or to other chapters.
6. **Words.** "ConvNeXt", "STFT", "FFT", "GELU", "F0", "Hann", "phasor", "aperiodic", "kHz" and "Hz" are in the project lexicon.
7. **Shared method.** Follow `video/SKILL.md` and `@beff/aula-method` RULES.md. Use `paragraph` from this kit.
8. **No music.** `music: false`, as the other videos of this folder (the owner's choice for the series).
