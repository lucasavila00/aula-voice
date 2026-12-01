"""The Whisper word error rate of each system on the test set.

The model and the text normalization are the data pipeline's screen (aula_voice.data.screen):
`openai/whisper-small.en` at a pinned revision, greedy decoding, and Whisper's English normalizer on
both texts. A cue longer than 30 s is transcribed in Whisper's long-form mode (with timestamps).

The rate of a system is over all its words: the sum of the word errors over the sum of the words of
the texts. The gate (in __main__.py): run 1's rate is at most Kokoro's plus 0.5 points.

aula's text has many compound names (TypeScript, WebAssembly), and Whisper often writes them as two
words ("type script"). So a second rate, "compounds joined", first joins two neighbouring words of
one text when together they make one word of the other text. Both rates are in the report.
"""

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from ..data.pins import WHISPER_REPO, WHISPER_REVISION
from ..data.screen import SAMPLE_RATE, Whisper, edit_distance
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
                                         do_sample=False, return_timestamps=True, condition_on_prev_tokens=False)
        return self.processor.batch_decode(tokens, skip_special_tokens=True)[0].strip()


def score(whisper: LongWhisper, cues: list[dict], folder: Path, batch: int = 8) -> dict:
    """The transcript and word errors of each cue whose audio is in `folder` (see systems.synthesize),
    cached in `folder/wer.json` after each batch, while the model file stays the same."""
    index = json.loads((folder / "index.json").read_text())
    cache_path = folder / "wer.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    if cache.get("whisper") != f"{WHISPER_REPO}@{WHISPER_REVISION}" or cache.get("model_sha256") != index["model_sha256"]:
        cache = {"whisper": f"{WHISPER_REPO}@{WHISPER_REVISION}", "model_sha256": index["model_sha256"], "cues": {}}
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
        reference, hypothesis = whisper.normalize(cue["text"]), whisper.normalize(cache["cues"][cue["id"]]["heard"])
        joined = join_compounds(reference, hypothesis)
        rows[cue["id"]] = {"heard": cache["cues"][cue["id"]]["heard"], "words": len(reference),
                           "errors": edit_distance(reference, hypothesis), "joined_words": len(joined[0]),
                           "joined_errors": edit_distance(*joined)}
    total = lambda key: sum(r[key] for r in rows.values())  # noqa: E731
    return {"wer": total("errors") / max(total("words"), 1), "words": total("words"), "errors": total("errors"),
            "wer_joined": total("joined_errors") / max(total("joined_words"), 1),
            "errors_joined": total("joined_errors"), "cues": rows,
            "cues_with_errors": sum(1 for r in rows.values() if r["errors"])}
