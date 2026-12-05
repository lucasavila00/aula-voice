# Guide: The Body

1. **One path.** This video opens everything before the head: tokens → text encoder → durations → Expand → frame transformer A → frame transformer B → the 192-number body input. No research history.
2. **Shared names.** Expand, tokens, pad, frame (12.5 ms / 80 per second), pitch / voicing / energy, head. Prefer “frame transformer A / B” in speech; “acoustic stack” only as an alias for B once defined. Do not point at other videos by position.
3. **Define before use.** Frame transformer = each frame looks at its neighbours so sounds blend. Body input = B’s 192 numbers per frame, not the raw token embedding.
4. **Schematic pictures.** Structure boxes and arrows; no invented measured curves.
5. **Shared method.** `video/SKILL.md` and `@beff/aula-method` RULES.md.
