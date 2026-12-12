"""Step 1 of issue #165: listen to the teacher for Brazilian Portuguese.

    uv run --frozen --with misaki==0.9.4 python scripts/pt_br_teacher.py
    uv run python -m aula_voice.play runs/pt-br-teacher

The script makes the fixed tokens of `listen/probes-pt-br.json` with Python misaki
`EspeakG2P("pt-br")` on the locked `espeakng-loader` and `phonemizer`, and writes them to
`listen/probe-tokens-pt-br.json`. This step does not need aula. Then it speaks each probe with
Kokoro v1.0's `pf_dora`, `pm_alex` and `pm_santa` on the CPU, at speed 1, into
`runs/pt-br-teacher/<voice>/<probe>.wav`.

The gate: the owner listens. Go when one voice has a Brazilian accent, says each word of the probes
correctly and has no noise.
"""

import argparse
import json
import re
import sys
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROBES = ROOT / "listen" / "probes-pt-br.json"
TOKENS = ROOT / "listen" / "probe-tokens-pt-br.json"
KOKORO_DIR = ROOT / "data" / "kokoro"
OUT = ROOT / "runs" / "pt-br-teacher"
LANGUAGE = "pt-br"
SPEED = 1.0
# Kokoro v1.0's Brazilian Portuguese voices, at the revision of `aula_voice.data.pins`:
# voice: (path in the repository, SHA-256).
VOICES = {
    "pf_dora": ("voices/pf_dora.bin", "3da7b5b2d91847ebf5646f57631af6ececae3c29a89cd300f06edf9aa6cfe9ee"),
    "pm_alex": ("voices/pm_alex.bin", "0175c753f59c54e7fd5a995bedef0c5ff2fb67e0043dd3dcb2ae74ec2acbeb2a"),
    "pm_santa": ("voices/pm_santa.bin", "8b012db3185778afe2e45a62cbad69db73021774fe68dda634bcc748a982eede"),
}


def load_probes():
    return json.loads(PROBES.read_text(encoding="utf-8"))


def make_tokens(probes):
    """The fixed tokens of each probe: one batch of phonemes and token ids (no pads), from misaki."""
    from misaki.espeak import EspeakG2P

    from aula_voice.data.kokoro import MAX_TOKENS
    from aula_voice.text import VOCAB, tokenize

    g2p = EspeakG2P(LANGUAGE)
    entries = []
    for probe in probes:
        phonemes = g2p(probe["text"])[0].strip()
        outside = sorted({symbol for symbol in phonemes if symbol not in VOCAB})
        if outside:
            raise SystemExit(f"{probe['id']}: symbols outside Kokoro's table: {outside}")
        ids = tokenize(phonemes)
        if not 0 < len(ids) <= MAX_TOKENS:
            raise SystemExit(f"{probe['id']}: {len(ids)} tokens; a probe is one batch of 1 to {MAX_TOKENS}")
        entries.append({"id": probe["id"], "text": probe["text"], "batches": [{"phonemes": phonemes, "ids": ids}]})
    return entries


def tokens_text(entries):
    """The text of `listen/probe-tokens-pt-br.json`: one line for each list of ids, as in probe-tokens.json."""
    saved = {
        "language": LANGUAGE,
        "misaki": version("misaki"),
        "phonemizer": version("phonemizer"),
        "espeakng-loader": version("espeakng-loader"),
        "probes": entries,
    }
    text = json.dumps(saved, ensure_ascii=False, indent=1)
    text = re.sub(r"\[\s*(\d+(?:,\s*\d+)*)\s*\]", lambda m: "[" + ", ".join(re.findall(r"\d+", m.group(1))) + "]", text)
    return text + "\n"


def speak(entries):
    """`runs/pt-br-teacher/<voice>/<probe>.wav`: each probe with each voice, 24 kHz mono."""
    import numpy as np
    import soundfile

    from aula_voice.config import Config
    from aula_voice.data.kokoro import STYLE, Kokoro
    from aula_voice.data.pins import KOKORO_REPO, KOKORO_REVISION, fetch

    base = f"https://huggingface.co/{KOKORO_REPO}/resolve/{KOKORO_REVISION}/"
    voices = {voice: fetch(base + remote, KOKORO_DIR / f"{voice}.bin", sha) for voice, (remote, sha) in VOICES.items()}
    rate = Config().sample_rate
    kokoro = Kokoro(KOKORO_DIR, device="cpu")
    for voice, path in voices.items():
        # The class of the pipeline loads the style rows of `bf_emma` (`pins.KOKORO_VOICE`). The session
        # is the same for every voice; only the style rows change.
        kokoro.styles = np.fromfile(path, dtype="<f4").reshape(-1, STYLE)
        for entry in entries:
            ids = entry["batches"][0]["ids"]
            audio, _ = kokoro(ids, SPEED)
            target = OUT / voice / f"{entry['id']}.wav"
            target.parent.mkdir(parents=True, exist_ok=True)
            soundfile.write(str(target), np.clip(audio, -1, 1), rate, subtype="PCM_16")
            print(f"{voice} {entry['id']}: {len(ids)} tokens, {len(audio) / rate:.1f} s", flush=True)


def write_notes(probes):
    """`runs/pt-br-teacher/notes.txt`: the text of each probe, shown above the grid of the play page."""
    lines = [
        "Kokoro v1.0, Brazilian Portuguese, speed 1. The rows are the probes, the columns are the voices.",
        "Gate (issue #165, step 1): go when one voice has a Brazilian accent, says each word of the probes",
        "correctly and has no noise.",
        "",
        *(f"{p['id']} ({p['kind']}): {p['text']}" for p in probes),
    ]
    (OUT / "notes.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="write the fixed tokens again when the file differs")
    args = parser.parse_args(argv)
    probes = load_probes()
    entries = make_tokens(probes)
    text = tokens_text(entries)
    if TOKENS.is_file() and TOKENS.read_text(encoding="utf-8") != text and not args.force:
        raise SystemExit(f"{TOKENS} is not what this front end makes; pass --force to write it again")
    TOKENS.write_text(text, encoding="utf-8")
    print(f"Wrote {TOKENS}", file=sys.stderr)
    speak(entries)
    write_notes(probes)


if __name__ == "__main__":
    main()
