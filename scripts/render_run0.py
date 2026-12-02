"""Speak the probe texts of the listening page with one run 0 (tiny-voca) training checkpoint.

Run 0 does not write samples. `aula_voice.listen pull` calls this script with
tiny-voca's own Python, once for each new checkpoint:

    data/run0/venv/bin/python scripts/render_run0.py STEP.pt OUT_DIR TEXTS.json

TEXTS.json maps a probe id to its text. The script writes OUT_DIR/<id>.flac
(24 kHz, 16-bit FLAC). It needs TINY_VOCA_FRONTEND=own and DIZIONE_DATA (the phonemizer data).
"""

import json
import sys
import tempfile
from pathlib import Path

import soundfile as sf
import torch
from tiny_voca import infer
from tiny_voca.config import CHECKPOINT_FORMAT
from tiny_voca.text import frontend_fingerprint, frontend_identity


def main(checkpoint, out_dir, texts_path):
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = {k[6:]: v for k, v in state["system"].items() if k.startswith("model.")}
    inference = {
        "format_version": CHECKPOINT_FORMAT,
        "config": state["config"],
        "step": state["step"],
        "frontend": {**frontend_identity(), "fingerprint": frontend_fingerprint()},
        "annotation": state.get("annotation"),
        "model": model,
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "inference.pt"
        torch.save(inference, path)
        tts = infer.load_model(path)
    texts = json.loads(Path(texts_path).read_text())
    for sentence_id, text in texts.items():
        with torch.inference_mode():
            wave, _ = infer.speak_text(tts, text, tts.config.speakers[0])
        sf.write(out_dir / f"{sentence_id}.flac", wave.numpy().clip(-1, 1), tts.config.sample_rate,
                 subtype="PCM_16", format="FLAC")
        print(f"step {state['step']}: {sentence_id}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
