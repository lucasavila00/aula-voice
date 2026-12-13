"""Check the word starts of a Portuguese or Spanish set against MMS_FA (issue #165 step 4, #172).

The one-off check of issue #70 (scripts/durfix_check.py, commit c3f3357), for Portuguese and for
Spanish. It reads a finished set with durfix labels, and for the first clips of the validation
split it compares the start of each word, from the labels, with the start that torchaudio's
MMS_FA gives on the clip's audio. The error is the label less the aligner, in ms (more than 0:
late).

MMS_FA reads Latin letters without accents. A word is lower case, with its accents removed, and its
marks dropped. A word with a number, or with no letters, has no aligner start and is left out.
The check itself needs no language (the accents are stripped either way); `--language pt-BR` or
`--language es-419` records the language in the output and must match the set's settings.

If the median absolute error of a word start is within KEEP_MS, the constants of durfix stay at the
set's own frames. Else the first frames are moved by the median signed error, in frames, and the set
must be made again. Run it from the aula-voice checkout, with torchaudio:

    uv run --frozen --with 'torchaudio>=2.8,<2.12' python scripts/durfix_check_pt.py --set data/sets/SET
    uv run --frozen --with 'torchaudio>=2.8,<2.12' python scripts/durfix_check_pt.py --set data/sets/SET --language es-419

It prints one JSON line.
"""

import argparse
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import torch
import torchaudio

from aula_voice.data.build import SAMPLE_RATE, from_pcm, iter_clips
from aula_voice.text import PAD, VOCAB

SPACE = VOCAB[" "]
HOP = 300
FRAME_MS = HOP / SAMPLE_RATE * 1000
CLIPS = 200
KEEP_MS = 10


def strip_accents(text: str) -> str:
    folded = unicodedata.normalize("NFD", text.lower().replace("’", "'"))
    return "".join(ch for ch in folded if unicodedata.category(ch) != "Mn")


def letters(word: str) -> str:
    """The word for MMS_FA, or "" for a word with a number or with no letters."""
    plain = strip_accents(word)
    if re.search(r"\d", plain):
        return ""
    return re.sub(r"[^a-z']", "", plain).strip("'")


def label_starts_ms(ids, durations) -> list[float]:
    """The start of each word, in ms from the start of the audio (the pads included). A word
    boundary is a space token or a pad, as in timing_eval.py."""
    starts, at, boundary = [], 0, True
    for token, frames in zip(ids, durations):
        token = int(token)
        if token in (SPACE, PAD):
            boundary = True
        elif boundary:
            starts.append(at * FRAME_MS)
            boundary = False
        at += int(frames)
    return starts


def load_aligner(device: str):
    bundle = torchaudio.pipelines.MMS_FA
    model = bundle.get_model(with_star=False).to(device).eval()
    return bundle, model, bundle.get_tokenizer(), bundle.get_aligner()


def aligned_starts_ms(parts, audio, words, device: str) -> list[float | None]:
    bundle, model, tokenizer, aligner = parts
    index = [i for i, word in enumerate(words) if word]
    wave = torchaudio.functional.resample(torch.from_numpy(audio)[None], SAMPLE_RATE, bundle.sample_rate)
    with torch.inference_mode():
        emission, _ = model(wave.to(device))
        spans = aligner(emission[0], tokenizer([words[i] for i in index]))
    seconds = wave.size(1) / bundle.sample_rate / emission.size(1)
    starts = [None] * len(words)
    for i, span in zip(index, spans):
        starts[i] = float(span[0].start) * seconds * 1000
    return starts


def measure(set_dir: Path, clips: int, device: str, language: str | None = None) -> dict:
    manifest = json.loads((set_dir / "manifest.json").read_text())
    settings = manifest.get("settings") or {}
    found = settings.get("language")  # an English set omits it
    if language is not None and found is not None and language != found:
        raise ValueError(f"--language {language} but the set is {found}")
    durations = settings["durations"]
    parts = load_aligner(device)
    errors, used, skipped = [], 0, 0
    for row, arrays in iter_clips(set_dir, split="validation"):
        if used == clips:
            break
        words = row["text"].split()
        labels = label_starts_ms(arrays["ids"], arrays["durations"])
        spoken = [letters(word) for word in words]
        if len(labels) != len(words) or not any(spoken):
            skipped += 1
            continue
        aligned = aligned_starts_ms(parts, from_pcm(arrays["audio"]), spoken, device)
        errors += [label - got for label, got in zip(labels, aligned) if got is not None]
        used += 1
    values = np.asarray(errors)
    median_abs = float(np.median(np.abs(values)))
    keep = median_abs <= KEEP_MS
    first = durations["first_frames"]
    if not keep:
        first = round(first + float(np.median(values)) / FRAME_MS)
    return {
        "set": str(set_dir),
        "language": language or found,
        "clips": used,
        "skipped_clips": skipped,
        "words": len(errors),
        "word_start_ms": {
            "median_signed": round(float(np.median(values)), 1),
            "median_abs": round(median_abs, 1),
            "p95_abs": round(float(np.percentile(np.abs(values), 95)), 1),
        },
        "keep": keep,
        "first_frames": first,
        "decay_frames": durations["decay_frames"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", type=Path, required=True,
                        help="a finished Portuguese or Spanish set with durfix labels")
    parser.add_argument("--language", choices=("pt-BR", "es-419"), default=None,
                        help="the language of the set (pt-BR or es-419); recorded in the output and "
                             "checked against the set settings. Left out: the set's own language")
    parser.add_argument("--clips", type=int, default=CLIPS)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    print(json.dumps(measure(args.set, args.clips, args.device, args.language), ensure_ascii=False))


if __name__ == "__main__":
    main()
