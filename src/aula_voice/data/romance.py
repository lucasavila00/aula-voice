"""The Portuguese and Spanish sets with the symbols of our G2P (issue #199). Two commands:

    .venv/bin/python -m aula_voice.data phonemes --language pt-BR --texts data/texts/intonation-pt-br.jsonl \\
        --aula <aula clone> --kokoro data/kokoro --out data/sets/<new set>
    .venv/bin/python -m aula_voice.data symbols --set <a set with own-sound durations> --out data/sets/<new set>

`phonemes` makes a set from texts that already have their phonemes (scripts/intonation_romance.py). It is `build.ensure`
with Kokoro's F0 curve, on the CPU. Only the source of the token ids is new: the field `teacher` of the text list, not
`aula tokens`. Give the result to `phonevoice` and `durfix` as any Kokoro set.

`symbols` copies a set with the labels in the symbols of the G2P (g2p/romance/espeak.py). The label says what the
teacher read, so the table changes letters only and no G2P runs. The ids and the durations change. The audio, the
pitch, the voicing and the energy are hard links, and each clip stays in its split. A clip with a sound that has no
symbol is left out (reason `sound`).
"""

import json
import multiprocessing
import os
import re
import shutil
import time
from collections import Counter
from pathlib import Path

import numpy as np

from ..g2p.romance import espeak
from ..text import tokenize
from . import build
from .build import atomic_write, labels_sha256, npy_bytes, read_rows, sha256
from .phonevoice import _link
from .screen import edit_distance
from .testset import TestSet, normalize


# Two spellings of one sound. Whisper hears "Por que o jogo parou?" as "Porque o jogo parou?", and the screen must not refuse
# each such question.
_ONE_SOUND = (("por quê", "porque"), ("por que", "porque"), ("por qué", "porque"), ("porquê", "porque"), ("quê", "que"), ("qué", "que"))


def one_sound(text: str) -> list[str]:
    """The words of `text`, with one spelling for the words of `_ONE_SOUND`."""
    words = " ".join(re.findall(r"\w+", text.lower()))
    for spelled, same in _ONE_SOUND:
        words = re.sub(rf"\b{spelled}\b", same, words)
    return words.split()


class PhonemeTools(build.Tools):
    """Kokoro with the phonemes of the text list."""

    def __init__(self, rows: list[dict], *args, **more):
        super().__init__(*args, **more)
        self.teacher = {row["text"]: row["teacher"] for row in rows}

    def tokens(self, texts: list[str]) -> list[list[dict]]:
        return [[{"phonemes": self.teacher[t], "ids": tokenize(self.teacher[t])}] for t in texts]

    def screen(self, waves: list[np.ndarray], texts: list[str]) -> list[tuple[str, dict]]:
        out = []
        for text, (heard, compared) in zip(texts, super().screen(waves, texts), strict=True):
            words = one_sound(text)
            errors = edit_distance(words, one_sound(heard))
            out.append((heard, {**compared, "errors": errors, "words": len(words)} if errors < compared["errors"] else compared))
        return out


def _tools(rows: list[dict], kokoro: Path, language: str) -> PhonemeTools:
    return PhonemeTools(rows, kokoro, "cpu", pitch_tracker="kokoro", language=language)


def _some_shards(numbers: list[int], texts: Path, aula: Path, kokoro: Path, out: Path, language: str, exact_words: int,
                 threads: int) -> None:
    import torch

    torch.set_num_threads(threads)
    rows, size = build.read_texts(texts), build.SHARD_SIZE
    made = build.settings(0.0, 15.0, size, "kokoro", exact_words, language)
    tools, testset = _tools(rows, kokoro, language), TestSet.from_aula(aula)
    for number in numbers:
        part, directory = rows[number * size : (number + 1) * size], build.shard_dir(out, number)
        texts_sha = build.shard_texts_sha(part)
        if build.read_done(directory, made, texts_sha) is None:
            earlier = {normalize(r["text"]) for r in rows[: number * size]}
            build.make_shard(directory, number, part, earlier, testset, tools, made, texts_sha)


def render(texts: Path, aula: Path, kokoro: Path, out: Path, language: str, workers: int = 4, exact_words: int = 2) -> dict:
    """Make the set `out` of the text list `texts`, with `workers` processes on the CPU."""
    rows = build.read_texts(texts)
    shards = range(-(-len(rows) // build.SHARD_SIZE))
    threads = max(1, (os.cpu_count() or 2) // (2 * workers))
    context = multiprocessing.get_context("spawn")
    jobs = [context.Process(target=_some_shards, args=([*shards][n::workers], texts, aula, kokoro, out, language, exact_words, threads))
            for n in range(workers)]
    for job in jobs:
        job.start()
    for job in jobs:
        job.join()
    if any(job.exitcode for job in jobs):
        raise RuntimeError("a process failed: see its error above")
    return build.ensure(out, texts, None, aula, kokoro, "cpu", min_seconds=0.0, tools=_tools(rows, kokoro, language),
                        pitch_tracker="kokoro", exact_words=exact_words, language=language)


def table_sha256() -> str:
    """The version of the labels: the bytes of the table's file."""
    return sha256(Path(espeak.__file__).read_bytes())


def labels(row: dict, durations: np.ndarray, code: str) -> tuple[str, np.ndarray, np.ndarray] | None:
    """The phonemes, ids and durations of a clip in the symbols of the G2P. None: a sound has no symbol."""
    said = espeak.WORD.findall(re.sub("[¿¡]", "", row["text"]))
    words = said if len(said) == len(espeak.WORD.findall(row["phonemes"])) else None
    # The ids leave out a character that Kokoro does not have, so the letters here are those of the ids.
    letters = "".join(c for c in row["phonemes"] if tokenize(c))
    steps = espeak.convert(letters, code, words)
    if steps is None:
        return None
    if len(letters) + 2 != len(durations):
        raise ValueError(f"{row['id']}: {len(letters)} letters, but {len(durations)} durations")
    out = espeak.text(steps)
    ids = np.array([0, *tokenize(out), 0], np.int16)
    spread = np.array([durations[0], *espeak.spread(steps, durations[1:-1].tolist()), durations[-1]], np.int16)
    if len(ids) != len(spread) or spread.sum() != durations.sum() or spread.min() < 1:
        raise AssertionError(f"{row['id']}: the table broke the frames of {out!r}")
    return out, ids, spread


def relabel(source: Path, out: Path, log=print) -> dict:
    """Write the set `out`: `source` with the symbols of the G2P."""
    source, out = Path(source), Path(out)
    if out.exists():
        raise ValueError(f"{out} exists: give a new name")
    manifest = json.loads((source / "manifest.json").read_text())
    old = manifest["settings"]
    if "g2p" in old["text"] or "durations" not in old:
        raise ValueError(f"{source} must have the phonemes of eSpeak NG and own-sound durations")
    # `aula tokens` made the phonemes of the old recordings, and the text list those of the new ones. The labels of both
    # now come from the table, so the settings name only the table.
    made = {**old, "text": {"aula": old["text"]["aula"], "g2p": table_sha256()}}
    began, clips, hours, reasons, shard_sha = time.time(), Counter(), Counter(), Counter(), {}
    excluded = set(manifest["excluded_ids"])
    for name in manifest["shard_dirs"]:
        new = out / name
        new.mkdir(parents=True)
        done, rows = json.loads((source / name / "done.json").read_text()), read_rows(source / name)
        durations = np.load(source / name / "durations.npy")
        ids_parts, duration_parts, at = [np.zeros(0, np.int16)], [np.zeros(0, np.int16)], 0
        for row in rows:
            if not row["kept"]:
                reasons[build.reason_of(row)] += 1
                continue
            found = labels(row, durations[slice(*row["tokens"])], old["language"])
            row["teacher"] = row["phonemes"]
            if found is None:
                row.update(kept=False, reason="sound: no symbol")
                reasons["sound"] += 1
                continue
            row["phonemes"], ids, spread = found
            row["tokens"], at = [at, at + len(ids)], at + len(ids)
            row["labels_sha256"] = labels_sha256(ids, spread)
            ids_parts.append(ids)
            duration_parts.append(spread)
            if row["id"] not in excluded:
                clips[row["split"]] += 1
                hours[row["split"]] += row["seconds"] / 3600
        files = {**done["files"]}
        for array in ("audio", "prosody"):
            _link(source / name / f"{array}.npy", new / f"{array}.npy")
        data = {"ids.npy": npy_bytes(np.concatenate(ids_parts)), "durations.npy": npy_bytes(np.concatenate(duration_parts)),
                "rows.jsonl": "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()}
        for file, content in data.items():
            atomic_write(new / file, content)
            files[file] = sha256(content)
        kept = [r for r in rows if r["kept"]]
        done = {**done, "settings": made, "files": files, "kept": len(kept), "seconds": round(sum(r["seconds"] for r in kept), 3),
                "relabeled": {"from_files": done["files"], "text": "the table of g2p/romance/espeak.py"}}
        atomic_write(new / "done.json", json.dumps(done, indent=1, ensure_ascii=False).encode())
        shard_sha[str(done["shard"])] = sha256(json.dumps(files, sort_keys=True))
    result = {**manifest, "settings": made, "clips": dict(clips), "hours": round(sum(hours.values()), 4),
              "hours_by_split": {k: round(v, 4) for k, v in hours.items()}, "refused": dict(reasons), "made_now": len(shard_sha),
              "shard_sha256": shard_sha, "relabeled_from": {"set": str(source), "shard_sha256": manifest["shard_sha256"]}}
    shutil.copy(espeak.__file__, out / "espeak.py")  # the table of these labels
    atomic_write(out / "manifest.json", json.dumps(result, indent=1, ensure_ascii=False).encode())
    log(json.dumps({"wall_s": round(time.time() - began, 1)}))
    return result
