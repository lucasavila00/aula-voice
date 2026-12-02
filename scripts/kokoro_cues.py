"""Kokoro v1.0 `bf_emma` on a list of cues: token ids, durations and audio, as aula's narration
calls the model (one call per cue here: every cue of a chapter is below 510 phonemes). The token
ids come from aula's own text code (`aula tokens`, aula_text.py).

    uv run python scripts/kokoro_cues.py cues.json out.json [--audio-dir data/kokoro-cues]

Kokoro's durations are frames of 600 samples. `student_durations` doubles them for the student's
frame of 300 samples.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf

from aula_voice import aula_text

KOKORO = Path("data/kokoro")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cues", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--audio-dir", type=Path)
    args = parser.parse_args()
    cues = json.loads(args.cues.read_text(encoding="utf-8"))
    styles = np.fromfile(KOKORO / "bf_emma.bin", dtype="<f4").reshape(-1, 256)
    session = ort.InferenceSession(str(KOKORO / "model.onnx"), providers=["CPUExecutionProvider"])
    out = []
    batches = aula_text.token_batches(cues, aula_text.checkout())
    for i, text in enumerate(cues):
        if len(batches[i]) != 1:
            raise ValueError(f"cue {i} is {len(batches[i])} Kokoro runs; split it")
        phonemes, ids = batches[i][0]["phonemes"], batches[i][0]["ids"]
        audio, durations = session.run(None, {"input_ids": np.array([[0, *ids, 0]]), "style": styles[len(ids) - 1][None],
                                               "speed": np.array([1.0], np.float32)})
        durations = np.rint(durations[0]).astype(int)
        if args.audio_dir:
            args.audio_dir.mkdir(parents=True, exist_ok=True)
            sf.write(args.audio_dir / f"{i:03d}.wav", audio[0], 24000)
        out.append({"text": text, "phonemes": phonemes, "input_ids": [0, *ids, 0],
                    "kokoro_durations": durations.tolist(), "student_durations": (2 * durations).tolist(),
                    "samples": int(audio.shape[1])})
        print(f"cue {i}: {len(ids)} tokens, {audio.shape[1] / 24000:.2f} s, durations sum {durations.sum() * 600 / 24000:.2f} s")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
