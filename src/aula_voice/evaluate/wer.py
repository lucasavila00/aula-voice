"""The Whisper word error rate of each system on the test set.

The model and the comparison are the data pipeline's screen (aula_voice.data.screen):
`openai/whisper-small.en` at a pinned revision, greedy decoding, and on both texts either Whisper's
English normalizer alone ("raw") or the screen's fixed comparison ("fixed": brackets, spelled
letters, file dots, names; version `NORMALIZATION`). Portuguese uses `openai/whisper-small`,
language `pt`, Whisper's basic normalizer, and `NORMALIZATION_PT`; Spanish uses the same model
at the same pinned revision, language `es`, the basic normalizer, and `NORMALIZATION_ES`. A cue longer than 30 s is
transcribed in Whisper's long-form mode (with timestamps).

The rate of a system is over all its words: the sum of the word errors over the sum of the words of
the texts. The gate (in __main__.py): run 1's fixed rate is at most Kokoro's plus 0.5 points. The
raw rate is in the report too.

aula's text has many compound names (TypeScript, WebAssembly), and Whisper often writes them as two
words ("type script"). So a second rate, "compounds joined", first joins two neighbouring words of
one text when together they make one word of the other text (on the fixed words). All three rates
are in the report.
"""

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from ..data.screen import NORMALIZATION, SAMPLE_RATE, Whisper, edit_distance
from .cues import write_atomic

WINDOW_SECONDS = 30.0


def join_compounds(reference: list[str], hypothesis: list[str]) -> tuple[list[str], list[str]]:
    """Both word lists, with two neighbouring words of one list joined where the joined word is a
    word of the other list and the two parts are not ("type script" and "typescript")."""

    def join(words: list[str], other: set[str]) -> list[str]:
        out, i = [], 0
        while i < len(words):
            if i + 1 < len(words) and words[i] + words[i + 1] in other and not (
                words[i] in other and words[i + 1] in other
            ):
                out.append(words[i] + words[i + 1])
                i += 2
            else:
                out.append(words[i])
                i += 1
        return out

    hypothesis = join(hypothesis, set(reference))
    return join(reference, set(hypothesis)), hypothesis


class LongWhisper(Whisper):
    def transcribe_one(self, wave: np.ndarray, sample_rate: int) -> str:
        if len(wave) / sample_rate <= WINDOW_SECONDS - 0.5:
            return self.transcribe([wave], sample_rate)[0]
        import librosa

        audio = librosa.resample(wave, orig_sr=sample_rate, target_sr=SAMPLE_RATE, res_type="soxr_hq")
        inputs = self.processor.feature_extractor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt",
                                                  truncation=False, padding="longest", return_attention_mask=True)
        with self.torch.inference_mode():
            tokens = self.model.generate(inputs.input_features.to(self.device, self.dtype),
                                         attention_mask=inputs.attention_mask.to(self.device), num_beams=1,
                                         do_sample=False, return_timestamps=True, condition_on_prev_tokens=False,
                                         **self.generate_options())
        return self.processor.batch_decode(tokens, skip_special_tokens=True)[0].strip()


def score(whisper: LongWhisper, cues: list[dict], folder: Path, batch: int = 8) -> dict:
    """The transcript and word errors of each cue whose audio is in `folder` (see systems.synthesize),
    cached in `folder/wer.json` after each batch, while the model file stays the same."""
    index = json.loads((folder / "index.json").read_text())
    cache_path = folder / "wer.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    pin = f"{whisper.repo}@{whisper.revision}"
    if cache.get("whisper") != pin or cache.get("model_sha256") != index["model_sha256"]:
        cache = {"whisper": pin, "model_sha256": index["model_sha256"], "cues": {}}
    todo = [c for c in cues if c["id"] not in cache["cues"]]
    short, long = [], []
    for cue in todo:
        wave, rate = sf.read(folder / index["cues"][cue["id"]]["file"], dtype="float32")
        (short if len(wave) / rate <= WINDOW_SECONDS - 0.5 else long).append((cue, wave, rate))
    save = lambda: write_atomic(cache_path, json.dumps(cache, indent=1, ensure_ascii=False))  # noqa: E731
    for start in range(0, len(short), batch):
        group = short[start : start + batch]
        for (cue, _, _), text in zip(group, whisper.transcribe([w for _, w, _ in group], group[0][2])):
            cache["cues"][cue["id"]] = {"heard": text}
        save()
        print(f"whisper {folder.name}: {min(start + batch, len(short))}/{len(short)} short cues", flush=True)
    for number, (cue, wave, rate) in enumerate(long):
        cache["cues"][cue["id"]] = {"heard": whisper.transcribe_one(wave, rate)}
        save()
        print(f"whisper {folder.name}: {number + 1}/{len(long)} long cues", flush=True)
    save()
    rows = {}
    for cue in cues:
        rows[cue["id"]] = compare(whisper.normalizer, cue["text"], cache["cues"][cue["id"]]["heard"])
    return rates(rows, whisper.normalizer.version)


def compare(normalizer, text: str, heard: str) -> dict:
    """The word errors of one cue: fixed (the gate's), raw, and fixed with compounds joined."""
    reference, hypothesis = normalizer.pair(text, heard)
    raw = normalizer.raw(text), normalizer.raw(heard)
    joined = join_compounds(reference, hypothesis)
    return {"heard": heard, "words": len(reference), "errors": edit_distance(reference, hypothesis),
            "raw_words": len(raw[0]), "raw_errors": edit_distance(*raw), "joined_words": len(joined[0]),
            "joined_errors": edit_distance(*joined)}


def rates(rows: dict, normalization: str = NORMALIZATION) -> dict:
    """The rates of a system over its cues: errors over all the words."""
    total = lambda key: sum(r[key] for r in rows.values())  # noqa: E731
    return {"normalization": normalization, "wer": total("errors") / max(total("words"), 1),
            "words": total("words"), "errors": total("errors"),
            "wer_raw": total("raw_errors") / max(total("raw_words"), 1), "words_raw": total("raw_words"),
            "errors_raw": total("raw_errors"),
            "wer_joined": total("joined_errors") / max(total("joined_words"), 1),
            "errors_joined": total("joined_errors"), "cues": rows,
            "cues_with_errors": sum(1 for r in rows.values() if r["errors"])}
