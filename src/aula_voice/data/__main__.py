"""The data pipeline. See build.py.

    uv run --frozen python -m aula_voice.data build --texts texts.jsonl --aula ../aula --out data/sets/full \\
        --hours 25 --kokoro data/kokoro
    uv run --frozen python -m aula_voice.data verify --out <set> --count 50 --device cpu
    uv run --frozen python -m aula_voice.data pack --set data/full --out data/full.tar

`build` calls `ensure`: it makes only the shards that are missing or incomplete. `verify` makes the
first clips again and compares their hashes: the labels (token ids and durations) and the audio.
`pack` writes one plain tar of a finished set and its SHA-256 (see pack.py).

    uv run --frozen python -m aula_voice.data build --texts data/texts/train.jsonl --aula <aula clone> \
        --out data/sets/full-kokoro-f0 --hours 25 --pitch-tracker kokoro

makes the set with the pitch and voicing of Kokoro's own F0 curve (issue #63).

    uv run --frozen python -m aula_voice.data phonevoice --set data/sets/full-011-kokoro-f0 \
        --out data/sets/full-011-kokoro-f0-phonevoice

copies a set made with `--pitch-tracker kokoro` with the voicing from the phonemes (run 5, see
phonevoice.py). The pitch values, the energy, the audio, the ids and the durations stay the same.

    uv run --frozen python -m aula_voice.data durfix --set data/sets/full-011-kokoro-f0-phonevoice \
        --out data/sets/full-012-kokoro-f0-phonevoice-durfix

copies a set with corrected durations (issue #81, see durfix.py): each token's window holds its own
sound, not the sound of the next token. Only the durations change.

The Ming-3.0-tts teacher (issue #143, `UK_George`): render the texts in Ming's environment
(ming.py, scripts/setup_ming.sh), then make the set from the render (teacher.py):

    MING_DTYPE=bf16 <ming venv>/bin/python src/aula_voice/data/ming.py --texts data/texts/train.jsonl \
        --out data/george/render-train --ming-code <ming>/code --ming-weights <ming>/weights
    uv run --frozen python -m aula_voice.data build --teacher ming --render data/george/render-train \
        --texts data/texts/train.jsonl --aula <aula clone> --out data/sets/full-014-george-base --max-seconds 20

The short clips of issue #111 (single words, headings, phrases of 2 to 4 words; scripts/short_texts.py):
make them as their own set with no minimum length and an exact match for 1 or 2 words, give them the
same labels, then join them to the base set (see merge.py):

    uv run --frozen python -m aula_voice.data build --texts data/texts/short.jsonl --aula <aula clone> \
        --out data/sets/short-013-kokoro-f0 --pitch-tracker kokoro --min-seconds 0 --exact-words 2
    uv run --frozen python -m aula_voice.data phonevoice --set data/sets/short-013-kokoro-f0 \
        --out data/sets/short-013-kokoro-f0-phonevoice
    uv run --frozen python -m aula_voice.data durfix --set data/sets/short-013-kokoro-f0-phonevoice \
        --out data/sets/short-013-kokoro-f0-phonevoice-durfix
    uv run --frozen python -m aula_voice.data merge --set data/sets/full-012-kokoro-f0-phonevoice-durfix \
        --part data/sets/short-013-kokoro-f0-phonevoice-durfix --out data/sets/full-013-...
"""

import argparse
import json
from pathlib import Path

import numpy as np


def verify(args):
    from .build import from_pcm, iter_clips, labels_sha256, sha256, to_pcm

    if args.device == "cuda":
        import torch  # noqa: F401
    from .kokoro import Kokoro
    from .pins import KOKORO_VOICE

    voice = KOKORO_VOICE
    manifest = args.out / "manifest.json"
    if manifest.is_file():
        voice = json.loads(manifest.read_text()).get("settings", {}).get("voice", KOKORO_VOICE)
    kokoro = Kokoro(args.kokoro, args.device, voice=voice)
    clips = same_labels = same_audio = 0
    worst = 0.0
    for row, arrays in iter_clips(args.out):
        if clips == args.count:
            break
        clips += 1
        ids = [int(i) for i in arrays["ids"][1:-1]]  # the stored ids, without the pads
        audio, frames = kokoro(ids, row["speed"])
        same_labels += labels_sha256([0, *ids, 0], 2 * frames) == row["labels_sha256"]
        same_audio += sha256(to_pcm(audio).tobytes()) == row["audio_sha256"]
        stored = from_pcm(arrays["audio"])
        fresh = from_pcm(to_pcm(audio))  # the fresh audio after the same 16-bit rounding and clipping
        worst = max(worst, float(np.abs(stored - fresh).max()) if len(stored) == len(fresh) else float("inf"))
    result = {"device": args.device, "clips": clips, "same_labels": same_labels, "same_audio": same_audio}
    print(json.dumps({**result, "max_abs_difference": worst}))


def add_tracker(parser):
    from .prosody import TRACKERS

    parser.add_argument("--pitch-tracker", choices=TRACKERS, default="pyin",
                        help="pyin (CPU, the default), rmvpe (neural, on --device; issue #33), or kokoro "
                        "(Kokoro's own F0 curve, from the same Kokoro run; issue #63)")
    parser.add_argument("--rmvpe", type=Path, default=Path("data/rmvpe"), help="the pinned RMVPE weights (downloaded)")


def main():
    parser = argparse.ArgumentParser(
        prog="python -m aula_voice.data", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="make the missing shards of a data set (idempotent)")
    build.add_argument("--texts", type=Path, required=True, help="JSONL text list: id, text, source, optional speed")
    build.add_argument("--aula", type=Path, required=True, help="a clone of aula: its projects/ are the test set")
    build.add_argument("--out", type=Path, required=True)
    build.add_argument("--hours", type=float,
                       help="make shards until the kept clips reach this (left out: every text of the list)")
    build.add_argument("--kokoro", type=Path, default=Path("data/kokoro"), help="the pinned Kokoro files (downloaded)")
    build.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    build.add_argument("--shard-size", type=int, default=256, help="texts per shard")
    build.add_argument("--min-seconds", type=float, default=1.0)
    build.add_argument("--max-seconds", type=float, default=15.0)
    build.add_argument("--batch", type=int, default=32, help="clips per Whisper batch")
    build.add_argument("--workers", type=int, help="processes for the pitch tracker (default: CPUs - 2)")
    build.add_argument("--exact-words", type=int, default=0,
                       help="a text of this many words or fewer must match its transcript exactly (issue #111; "
                       "0: off, the word error rate rule only)")
    build.add_argument("--language", choices=("en-GB", "pt-BR", "es-419"), default="en-GB",
                       help="en-GB is English and is not written in the set. pt-BR writes the language, "
                            "the voice pf_dora, and the Portuguese Whisper screen. es-419 writes the "
                            "language, the voice ef_dora, and the Spanish Whisper screen.")
    build.add_argument("--voice", default=None,
                       help="the Kokoro voice. The default is bf_emma, pf_dora when the language is "
                            "pt-BR, or ef_dora when it is es-419.")
    add_tracker(build)
    build.add_argument("--teacher", choices=("kokoro", "ming"), default="kokoro",
                       help="kokoro (the default) or ming: read the Ming-3.0-tts render of --render, align it and "
                       "label it with RMVPE (issue #143, teacher.py); --pitch-tracker and --kokoro do not apply")
    build.add_argument("--render", type=Path, help="with --teacher ming: the render folder of ming.py")
    phones = commands.add_parser("phonevoice", help="copy a Kokoro-F0 set with the voicing from the phonemes (run 5)")
    phones.add_argument("--set", type=Path, required=True, help="a finished set made with --pitch-tracker kokoro")
    phones.add_argument("--out", type=Path, required=True, help="the new set folder (not the same as --set)")
    fix = commands.add_parser("durfix", help="copy a set with durations on their own sound (issue #81)")
    fix.add_argument("--set", type=Path, required=True, help="a finished set with Kokoro's durations")
    fix.add_argument("--out", type=Path, required=True, help="the new set folder (not the same as --set)")
    neural = commands.add_parser("g2p", help="copy a George set with the phonemes of the neural G2P (issue #189)")
    neural.add_argument("--set", type=Path, required=True, help="a finished set made with --teacher ming")
    neural.add_argument("--g2p", type=Path, required=True, help="the g2p.safetensors of a finished G2P run")
    neural.add_argument("--dictionary", type=Path, required=True, help="the G2P's data folder, with dictionary.jsonl")
    neural.add_argument("--out", type=Path, required=True, help="the new set folder (not the same as --set)")
    neural.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    neural.add_argument("--shards", type=int, help="only the first shards (a test: the set is not complete)")
    join = commands.add_parser("merge", help="join finished sets with the same labels into one set (issue #111)")
    join.add_argument("--set", type=Path, required=True, help="the base set; its shards come first")
    join.add_argument("--part", type=Path, action="append", required=True, help="a set to add (repeat for more)")
    join.add_argument("--out", type=Path, required=True, help="the new set folder")
    check = commands.add_parser("verify", help="make the first clips again and compare their hashes")
    check.add_argument("--out", type=Path, required=True)
    check.add_argument("--kokoro", type=Path, default=Path("data/kokoro"))
    check.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    check.add_argument("--count", type=int, default=50)
    tar = commands.add_parser("pack", help="write one plain tar of a finished set, and its SHA-256")
    tar.add_argument("--set", type=Path, required=True, help="the set folder (it must have manifest.json)")
    tar.add_argument("--out", type=Path, required=True, help="the tar file; its SHA-256 goes to <out>.sha256")
    said = commands.add_parser("phonemes", help="make a set from texts with their phonemes, on the CPU (issue #199)")
    said.add_argument("--texts", type=Path, required=True, help="a text list of scripts/intonation_romance.py")
    said.add_argument("--aula", type=Path, required=True, help="a clone of aula: its projects/ are the test set")
    said.add_argument("--kokoro", type=Path, default=Path("data/kokoro"))
    said.add_argument("--language", choices=("pt-BR", "es-419"), required=True)
    said.add_argument("--out", type=Path, required=True)
    said.add_argument("--workers", type=int, default=4)
    symbols = commands.add_parser("symbols", help="copy a Portuguese or Spanish set with the symbols of our G2P (issue #199)")
    symbols.add_argument("--set", type=Path, required=True, help="a finished set with own-sound durations (durfix)")
    symbols.add_argument("--out", type=Path, required=True, help="the new set folder (not the same as --set)")
    args = parser.parse_args()
    if args.command == "phonevoice":
        from .phonevoice import relabel as phone_relabel

        manifest = phone_relabel(args.set, args.out)
        print(json.dumps({k: manifest[k] for k in ("hours", "shards", "made_now", "clips")}))
    elif args.command == "durfix":
        from .durfix import relabel as durfix_relabel

        manifest = durfix_relabel(args.set, args.out)
        print(json.dumps({k: manifest[k] for k in ("hours", "shards", "made_now", "clips")}))
    elif args.command == "g2p":
        from ..g2p.words import load as load_words
        from .g2pset import relabel as g2p_relabel

        manifest = g2p_relabel(args.set, args.g2p, load_words(args.dictionary), args.out, args.device, shards=args.shards)
        print(json.dumps({k: manifest[k] for k in ("hours", "shards", "made_now", "clips", "refused")}))
    elif args.command == "phonemes":
        from .romance import render

        render(args.texts, args.aula, args.kokoro, args.out, args.language, args.workers)
    elif args.command == "symbols":
        from .romance import relabel as symbols_relabel

        manifest = symbols_relabel(args.set, args.out)
        print(json.dumps({k: manifest[k] for k in ("hours", "shards", "clips", "refused")}))
    elif args.command == "merge":
        from .merge import merge

        manifest = merge(args.set, args.part, args.out)
        print(json.dumps({k: manifest[k] for k in ("hours", "shards", "clips")}))
    elif args.command == "pack":
        from .pack import pack

        print(pack(args.set, args.out))
    elif args.command == "build":
        from .build import ensure

        ensure(
            args.out,
            args.texts,
            args.hours,
            args.aula,
            args.kokoro,
            args.device,
            args.shard_size,
            args.min_seconds,
            args.max_seconds,
            args.workers,
            args.batch,
            pitch_tracker=args.pitch_tracker,
            rmvpe_dir=args.rmvpe,
            exact_words=args.exact_words,
            language=args.language,
            voice=args.voice,
            teacher=args.teacher,
            render=args.render,
        )
    else:
        verify(args)


if __name__ == "__main__":
    main()
