"""Step 1 of issue #172: listen to the teacher for Latin American Spanish.

    uv run --frozen --with misaki==0.9.4 python scripts/es_teacher.py
    uv run python -m aula_voice.play runs/es-teacher

The script makes the fixed tokens of `listen/probes-es.json` with Python misaki `EspeakG2P` on the
locked `espeakng-loader`, for `es-419` (Latin American). The tokens go to `listen/probe-tokens-es.json`.
This step does not need aula.

Then it speaks each probe with Kokoro v1.0's `ef_dora`, `em_alex` and `em_santa` on the CPU, at speed
1. Each probe is spoken two times: the two renders must be the same bytes. The files are
`runs/es-teacher/es-<probe>-<voice>-es419.wav`. The check goes to `runs/es-teacher/determinism.json`
and the list of files to `runs/es-teacher/INDEX.md`.

Kokoro's table has no `¿` and no `¡`. They are dropped before the tokens (misaki keeps them; the
question and exclamation marks `?` and `!` stay). Any other symbol outside the table stops the script.

The gate: the owner (a Spanish speaker) listens. Go when one voice on `es-419` sounds Latin American,
says each word correctly and has no noise.
"""

import argparse
import io
import json
import re
import sys
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROBES = ROOT / "listen" / "probes-es.json"
TOKENS = ROOT / "listen" / "probe-tokens-es.json"
KOKORO_DIR = ROOT / "data" / "kokoro"
OUT = ROOT / "runs" / "es-teacher"
SPEED = 1.0
# The front end: the name in the output files, and the eSpeak NG voice of misaki.
G2P = "es419"
ESPEAK = {"es419": "es-419"}
DROPPED = {"¿", "¡"}
# Kokoro v1.0's Spanish voices, at the revision of `aula_voice.data.pins`: voice: (path, SHA-256).
VOICES = {
    "ef_dora": ("voices/ef_dora.bin", "f66ec66bd295acb18372e37008533a9a3228483ccd294e7538d5d9294ac9a532"),
    "em_alex": ("voices/em_alex.bin", "27809e9eafdcbcfff90a3016c697568676531de2a2c39cee29c96c7bd6b83e95"),
    "em_santa": ("voices/em_santa.bin", "ad43b774e1ca24d05c6161297d8aeb770ac3d29bb95daf516727af5f7d543683"),
}
REPEATS = 2


def load_probes():
    return json.loads(PROBES.read_text(encoding="utf-8"))


def make_tokens(probes, language):
    """The fixed tokens of each probe: one batch of phonemes and token ids (no pads), from misaki."""
    from misaki.espeak import EspeakG2P

    from aula_voice.data.kokoro import MAX_TOKENS
    from aula_voice.text import VOCAB, tokenize

    g2p = EspeakG2P(language)
    entries = []
    for probe in probes:
        phonemes = g2p(probe["text"])[0].strip()
        phonemes = "".join(symbol for symbol in phonemes if symbol not in DROPPED)
        outside = sorted({symbol for symbol in phonemes if symbol not in VOCAB})
        if outside:
            raise SystemExit(f"{probe['id']}: symbols outside Kokoro's table: {outside}")
        ids = tokenize(phonemes)
        if not 0 < len(ids) <= MAX_TOKENS:
            raise SystemExit(f"{probe['id']}: {len(ids)} tokens; a probe is one batch of 1 to {MAX_TOKENS}")
        entries.append({"id": probe["id"], "text": probe["text"], "batches": [{"phonemes": phonemes, "ids": ids}]})
    return entries


def tokens_text(entries, language):
    """The text of a tokens file: one line for each list of ids, as in probe-tokens-pt-br.json."""
    saved = {
        "language": language,
        "misaki": version("misaki"),
        "phonemizer": version("phonemizer"),
        "espeakng-loader": version("espeakng-loader"),
        "probes": entries,
    }
    text = json.dumps(saved, ensure_ascii=False, indent=1)
    text = re.sub(r"\[\s*(\d+(?:,\s*\d+)*)\s*\]", lambda m: "[" + ", ".join(re.findall(r"\d+", m.group(1))) + "]", text)
    return text + "\n"


def wav_bytes(audio, rate):
    import numpy as np
    import soundfile

    buffer = io.BytesIO()
    soundfile.write(buffer, np.clip(audio, -1, 1), rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def speak(entries_by_g2p):
    """`runs/es-teacher/es-<probe>-<voice>-<g2p>.wav`: each probe with each voice and token set, twice."""
    import numpy as np

    from aula_voice.config import Config
    from aula_voice.data.kokoro import STYLE, Kokoro
    from aula_voice.data.pins import KOKORO_REPO, KOKORO_REVISION, fetch

    base = f"https://huggingface.co/{KOKORO_REPO}/resolve/{KOKORO_REVISION}/"
    voices = {voice: fetch(base + remote, KOKORO_DIR / f"{voice}.bin", sha) for voice, (remote, sha) in VOICES.items()}
    rate = Config().sample_rate
    kokoro = Kokoro(KOKORO_DIR, device="cpu")
    checks = []
    OUT.mkdir(parents=True, exist_ok=True)
    for voice, path in voices.items():
        # The class of the pipeline loads the style rows of `bf_emma` (`pins.KOKORO_VOICE`). The session
        # is the same for every voice; only the style rows change.
        kokoro.styles = np.fromfile(path, dtype="<f4").reshape(-1, STYLE)
        for g2p, entries in entries_by_g2p.items():
            for entry in entries:
                ids = entry["batches"][0]["ids"]
                renders = []
                for _ in range(REPEATS):
                    audio, _ = kokoro(ids, SPEED)
                    renders.append(wav_bytes(audio, rate))
                same = all(render == renders[0] for render in renders)
                target = OUT / f"es-{entry['id']}-{voice}-{g2p}.wav"
                target.write_bytes(renders[0])
                checks.append({"file": target.name, "renders": REPEATS, "same_bytes": same, "sha256": sha256(renders[0])})
                print(f"{voice} {g2p} {entry['id']}: {len(ids)} tokens, {len(audio) / rate:.1f} s, same={same}", flush=True)
    return checks


def sha256(data):
    import hashlib

    return hashlib.sha256(data).hexdigest()


def write_index(probes, checks):
    """`runs/es-teacher/INDEX.md`: which file is which probe, voice and token set."""
    lines = [
        "# Spanish teacher samples (issue #172, step 1)",
        "",
        "Kokoro v1.0 at the pin of `aula_voice.data.pins` (revision `" + _revision() + "`), speed 1, CPU.",
        "The file is `es-<probe>-<voice>-es419.wav`: `es419` is misaki `es-419` (Latin American).",
        "Each render was made two times; `same` is the determinism check.",
        "",
        "| probe | text |",
        "| --- | --- |",
        *(f"| {p['id']} ({p['kind']}) | {p['text']} |" for p in probes),
        "",
        "| file | same |",
        "| --- | --- |",
        *(f"| {c['file']} | {c['same_bytes']} |" for c in checks),
        "",
    ]
    (OUT / "INDEX.md").write_text("\n".join(lines), encoding="utf-8")


def _revision():
    from aula_voice.data.pins import KOKORO_REVISION

    return KOKORO_REVISION


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="write the fixed tokens again when the file differs")
    parser.add_argument("--tokens-only", action="store_true", help="write the tokens and stop before Kokoro")
    args = parser.parse_args(argv)
    probes = load_probes()
    entries = make_tokens(probes, ESPEAK[G2P])
    text = tokens_text(entries, ESPEAK[G2P])
    if TOKENS.is_file() and TOKENS.read_text(encoding="utf-8") != text and not args.force:
        raise SystemExit(f"{TOKENS} is not what this front end makes; pass --force to write it again")
    TOKENS.write_text(text, encoding="utf-8")
    print(f"Wrote {TOKENS}", file=sys.stderr)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.tokens_only:
        return
    checks = speak({G2P: entries})
    (OUT / "determinism.json").write_text(json.dumps(checks, indent=1) + "\n", encoding="utf-8")
    write_index(probes, checks)


if __name__ == "__main__":
    main()
