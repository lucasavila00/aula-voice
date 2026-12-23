"""The source files of Portuguese and Spanish, each with its address, its SHA-256 and its license, and their sentences.

kaikki.org and Tatoeba replace their files, so the copy on disk is the pin.
"""

import bz2
import csv
import json
import re
from collections import Counter
from pathlib import Path

from ...data.pins import file_sha256

_CV = "https://huggingface.co/datasets/fsicoli/common_voice_17_0/resolve/8262c16bf297c87a9cd88c51997c4758ed7a8ba2/transcript"
_WIKTIONARY, _TATOEBA, _CC0 = "CC BY-SA 4.0 and GFDL (Wiktionary)", "CC BY 2.0 FR (Tatoeba)", "CC0 (Common Voice 17)"
# (address, SHA-256, license) of each file of a language.
SOURCES = {
    "pt-BR": {
        "kaikki-Portuguese.jsonl.gz": ("https://kaikki.org/dictionary/Portuguese/kaikki.org-dictionary-Portuguese.jsonl.gz",
                                       "0db87ddd508032c4e986fe818826801c9b167b2ee4f8315763166f0fa4014480", _WIKTIONARY),
        "tatoeba-por.tsv.bz2": ("https://downloads.tatoeba.org/exports/per_language/por/por_sentences.tsv.bz2",
                                "5d6a43324c5f8f0be4316b36eb4394ab271ffdab8cba4e6e9a265340840643b5", _TATOEBA),
        "cv17-pt-validated-sentences.tsv": (f"{_CV}/pt/validated_sentences.tsv",
                                            "3c0713000020112bdd63b5299f4d9da69700393499fd090e3a88eae5cc1e4aae", _CC0),
        "collector-pt.txt": ("https://raw.githubusercontent.com/common-voice/common-voice/5a4c810093f785121d45fe2f6c6b034042a1b1b4/"
                             "server/data/pt/sentence-collector.txt",
                             "bdabc8258ab0955aada07f75f31fae9fad8b1ca5d40899b92074610bb5aed13d", "CC0 (Common Voice)"),
    },
    "es-419": {
        "kaikki-Spanish.jsonl.gz": ("https://kaikki.org/dictionary/Spanish/kaikki.org-dictionary-Spanish.jsonl.gz",
                                    "b25cd18584e510c516e4c9afac42a87e5acfd6bc1a13ea96a94057899521a427", _WIKTIONARY),
        "tatoeba-spa.tsv.bz2": ("https://downloads.tatoeba.org/exports/per_language/spa/spa_sentences.tsv.bz2",
                                "dc9cbf6c7d2f18564a530769f021b4c9801d29e83be2771aa8d55898375a6e21", _TATOEBA),
        "cv17-es-validated-sentences.tsv": (f"{_CV}/es/validated_sentences.tsv",
                                            "ed3e82f04cd271ee061f81cd70108d33ea2cfb793f5ceadc0b4f42fe1fecb4ac", _CC0),
    },
}


def source(data: Path, name: str) -> Path:
    """A source file in `<data>/sources`, checked against its pin."""
    url, sha, _ = next(files[name] for files in SOURCES.values() if name in files)
    path = data / "sources" / name
    if not path.exists():
        raise SystemExit(f"{path} is missing. It came from {url}")
    if file_sha256(path) != sha:
        raise SystemExit(f"{path} is not the pinned file (SHA-256 {sha})")
    return path


def read_sentences(data: Path, language: str):
    """(source, sentence) for each sentence of the open sources of a language."""
    for name in SOURCES[language]:
        if name.startswith("tatoeba"):
            with bz2.open(source(data, name), "rt", encoding="utf-8") as stream:
                for line in stream:
                    yield "tatoeba", line.rstrip("\n").split("\t")[2]
        elif name.startswith("cv17"):
            with source(data, name).open(encoding="utf-8", newline="") as stream:
                rows = csv.reader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)
                next(rows)
                for row in rows:
                    if len(row) > 5:
                        text = row[1]
                        if len(text) > 1 and text[0] == text[-1] == '"':  # the quotes of the CSV format
                            text = text[1:-1].replace('""', '"')
                        yield "common-voice", re.sub(r" (?=[.,;:!?])", "", text)
        elif name.startswith("collector"):
            for line in source(data, name).read_text(encoding="utf-8").splitlines():
                yield "common-voice", line


def frequencies(data: Path, language: str) -> Counter:
    """How many times each word, in small letters, is in the open sentences. The count stays in `<data>/frequency.json`."""
    path = data / "frequency.json"
    if not path.exists():
        counts: Counter = Counter()
        for _, text in read_sentences(data, language):
            counts.update(re.findall(r"[^\W\d_]+", text.lower()))
        path.write_text(json.dumps(counts, ensure_ascii=False), encoding="utf-8")
    return Counter(json.loads(path.read_text(encoding="utf-8")))
