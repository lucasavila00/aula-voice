# Notes: the body

Source of truth: `../src/aula_voice/model.py` (`Student.encode`, `expand`, `predict_prosody`, `decode`), exported config (192 channels, 80 frames/s).

## Pipeline before the head

1. **Token embeddings + voice** → **text encoder** (`encode`): one 192-vector per token.
2. **Duration predictor** → whole-number frames per token.
3. **Expand**: repeats each token’s encoder state for that many frames; adds frame position and frame voice → frame timeline.
4. **Frame transformer A** (`prosody_stack` + `prosody_head`): from the timeline, predicts pitch, voicing, energy per frame (then `hard_prosody` clamps).
5. **Frame transformer B** (`acoustic_stack`): mixes the timeline state with `prosody_projection(condition)` → **`hidden` `[T, 192]`** — the **body input** to the head.
6. **Head** gets `hidden` + `condition` `[T, 3]`.

A **frame transformer** is a stack of blocks where each frame attends to other frames in the sequence, so neighbouring sounds share context.

Video 1 names Expand and the three curves but does not open A/B. Video 3 (the head) consumes the body input.
