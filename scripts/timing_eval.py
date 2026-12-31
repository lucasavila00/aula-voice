"""The timing measures of one checkpoint (issue #165, step 6).

    python scripts/timing_eval.py --set SET --checkpoint CKPT --out row.json

The row holds the duration loss on the validation clips, the clip-length error, and the word-start
error against the durfix labels. Word starts come from the token durations: a word boundary is a
space token (the space in the clip's phoneme string). The set rows do not store word starts.

The fourth measure, word starts against MMS_FA, runs in step 6. This repository does not depend on
torchaudio. `words_for_aligner` prepares the Portuguese words, and `aligner_word_starts_ms` is the
call step 6 makes. This command leaves that measure empty.
"""

import argparse
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import torch

from aula_voice.config import Config
from aula_voice.dataset import Clips, collate
from aula_voice.model import Student
from aula_voice.text import PAD, VOCAB
from aula_voice.pretrain import duration_loss

SPACE = VOCAB[" "]


def strip_accents(text: str) -> str:
    """Lower case, with combining marks removed (coração -> coracao)."""
    folded = unicodedata.normalize("NFD", text.lower())
    return "".join(ch for ch in folded if unicodedata.category(ch) != "Mn")


def words_for_aligner(text: str) -> str:
    """The words MMS_FA reads: lower case, accents removed, punctuation dropped.

    A number stays a digit. Step 6 replaces it with the words of eSpeak NG's reading before it
    calls the aligner, because MMS_FA reads letters.
    """
    return " ".join(re.findall(r"[a-z0-9]+", strip_accents(text)))


def word_start_frames(ids, durations) -> list[int]:
    """The frame index where each word starts.

    `ids` include the pad tokens. A word boundary is a space token. The pads are not words: the
    phoneme string has no pads, so the first word starts after the opening pad.
    """
    starts = []
    at = 0
    boundary = True
    for token, frames in zip(ids, durations):
        token, frames = int(token), int(frames)
        if token in (SPACE, PAD):
            boundary = True
        elif boundary:
            starts.append(at)
            boundary = False
        at += frames
    return starts


def clip_length_error_percent(predicted, teacher) -> float:
    """Absolute error of the summed frames, in percent of the teacher's length."""
    teacher_sum = sum(int(x) for x in teacher)
    predicted_sum = sum(int(x) for x in predicted)
    return abs(predicted_sum - teacher_sum) / teacher_sum * 100


def word_start_errors_ms(ids, predicted, teacher, hop, sample_rate) -> list[float]:
    """Signed error of each word start, in ms: predicted minus the teacher's start."""
    scale = hop / sample_rate * 1000
    left = word_start_frames(ids, predicted)
    right = word_start_frames(ids, teacher)
    if len(left) != len(right):
        raise ValueError("the predicted durations and the labels do not have the same words")
    return [(a - b) * scale for a, b in zip(left, right)]


def percent_stats(errors) -> dict:
    values = np.asarray(list(errors), dtype=np.float64)
    return {"median": float(np.median(values)), "p95": float(np.percentile(values, 95))}


def absolute_error_stats(errors_ms) -> dict:
    """Median and 95th percentile of the absolute error, in ms."""
    absolute = np.abs(np.asarray(list(errors_ms), dtype=np.float64))
    return {"median_abs": float(np.median(absolute)), "p95": float(np.percentile(absolute, 95))}


def signed_error_stats(errors_ms) -> dict:
    """Median signed error, median absolute error, and the 95th percentile of the absolute error.

    Step 6 uses this for the MMS_FA word starts. The signed error is predicted minus the aligner.
    """
    errors = np.asarray(list(errors_ms), dtype=np.float64)
    stats = absolute_error_stats(errors)
    stats["median_signed"] = float(np.median(errors))
    return stats


def aligner_word_starts_ms(audio, sample_rate, transcript: str) -> list[float]:
    """Word starts in milliseconds from torchaudio's MMS_FA on `audio`.

    `transcript` is the words from `words_for_aligner` (lower case, accents removed). Numbers must
    already be the words of eSpeak NG's reading. `audio` is the clip at `sample_rate` (the set's
    Kokoro audio, 24 kHz). Step 6 of issue #165 calls this. This repository does not depend on
    torchaudio, so the import fails here until that step.
    """
    try:
        import torchaudio
    except ImportError as error:
        raise RuntimeError(
            "MMS_FA needs torchaudio. Step 6 of issue #165 runs the aligner; "
            "this repository does not depend on torchaudio."
        ) from error
    bundle = torchaudio.pipelines.MMS_FA
    model = bundle.get_model().eval()
    tokenizer = bundle.get_tokenizer()
    aligner = bundle.get_aligner()
    wave = torch.as_tensor(audio, dtype=torch.float32)
    if wave.ndim == 1:
        wave = wave[None]
    if int(sample_rate) != int(bundle.sample_rate):
        wave = torchaudio.functional.resample(wave, int(sample_rate), int(bundle.sample_rate))
    with torch.inference_mode():
        emission, _ = model(wave)
        # One list of spans per word. The tokenizer takes the words, not one string.
        spans = aligner(emission[0], tokenizer(transcript.split()))
    seconds_per_frame = (wave.size(1) / bundle.sample_rate) / emission.size(1)
    starts = []
    for word in spans:
        if not word:
            continue
        starts.append(float(word[0].start) * seconds_per_frame * 1000)
    return starts


def load_model(checkpoint):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = Config.from_dict(state["config"])
    model = Student(config)
    model.load_state_dict(state["model"])
    model.eval()
    return config, model


def evaluate(set_dir, checkpoint) -> dict:
    """One row of the step 6 measures against the labels. The aligner measure is left empty."""
    config, model = load_model(checkpoint)
    clips = Clips(set_dir, "validation", config)
    if not len(clips):
        raise ValueError(f"{set_dir} has no validation clips")
    loss_sum, loss_count = 0.0, 0
    length_errors, word_errors = [], []
    with torch.inference_mode():
        for start in range(0, len(clips), 8):
            batch = collate([clips[i] for i in range(start, min(start + 8, len(clips)))])
            duration, hidden, mask, speeds = duration_loss(model, batch)
            predicted = model.predict_durations(hidden, mask, speeds)
            count = int(mask.sum())
            loss_sum += float(duration) * count
            loss_count += count
            for row, length in enumerate(batch["token_lengths"].tolist()):
                pred = predicted[row, :length].tolist()
                truth = batch["durations"][row, :length].tolist()
                ids = batch["tokens"][row, :length].tolist()
                length_errors.append(clip_length_error_percent(pred, truth))
                word_errors.extend(word_start_errors_ms(ids, pred, truth, config.hop, config.sample_rate))
    if not word_errors:
        raise ValueError(f"{set_dir} has no words on its validation clips")
    return {
        "validation_clips": len(clips),
        "duration_loss": loss_sum / loss_count,
        "clip_length_abs_error_percent": percent_stats(length_errors),
        "word_start_vs_labels_ms": absolute_error_stats(word_errors),
        "word_start_vs_aligner_ms": None,
        "aligner_note": "Step 6 runs MMS_FA. This command writes the measures against the labels.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="The timing measures of one checkpoint (issue #165, step 6)")
    parser.add_argument("--set", type=Path, required=True, help="A data folder made by aula_voice.data")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="One JSON row")
    args = parser.parse_args(argv)
    row = evaluate(args.set, args.checkpoint)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(row, indent=2, sort_keys=True) + "\n"
    args.out.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
