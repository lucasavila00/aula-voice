"""The test set: the real cues of aula's `projects/`. Their text must stay out of the training data.

A training text is refused when one of its sentences is a test sentence (after normalization), or
when it shares half or more of the word 4-grams of a test sentence, or half or more of its own
4-grams come from the test set (a near duplicate).
"""

import hashlib
import re
import subprocess
from collections import defaultdict
from pathlib import Path

SAY = re.compile(r"\bsay`((?:[^`\\]|\\.)*)`")
PARAGRAPH = re.compile(r"\bparagraph`")
LABELLED = re.compile(r"\b(?:heading|title):\s*\"((?:[^\"\\]|\\.)*)\"")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
N = 4
OVERLAP = 0.5
# A test sentence shorter than this (a heading) is refused only as a whole sentence.
MIN_WORDS = 6


def chapter_cues(source: str) -> list[str]:
    """The spoken text of a chapter or project module: its titles and headings, then one cue per
    paragraph (its `say` texts joined). The rules of scripts/chapter_cues.py, with titles added."""
    out = [m.group(1) for m in LABELLED.finditer(source)]
    for part in PARAGRAPH.split(source)[1:]:
        said = " ".join(m.group(1) for m in SAY.finditer(part))
        if said:
            out.append(said)
    return out


def normalize(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def sentences(text: str) -> list[str]:
    return [s for s in (normalize(part) for part in SENTENCE_END.split(text.strip())) if s]


def grams(sentence: str) -> set[tuple[str, ...]]:
    words = sentence.split()
    return {tuple(words[i : i + N]) for i in range(len(words) - N + 1)}


class TestSet:
    __test__ = False  # not a pytest class

    def __init__(self, cues: list[str], origin: dict | None = None):
        self.sentences = sorted({s for cue in cues for s in sentences(cue)})
        self.index: dict[tuple[str, ...], set[int]] = defaultdict(set)
        self.sizes = []
        for number, sentence in enumerate(self.sentences):
            found = grams(sentence)
            self.sizes.append(len(found))
            for gram in found:
                self.index[gram].add(number)
        self.exact = set(self.sentences)
        self.origin = {
            **(origin or {}),
            "sentences": len(self.sentences),
            "sha256": hashlib.sha256("\n".join(self.sentences).encode()).hexdigest(),
        }

    @classmethod
    def from_aula(cls, aula: Path) -> "TestSet":
        files = sorted(path for depth in ("*/*.ts", "*/*/*.ts") for path in (aula / "projects").glob(depth) if "node_modules" not in path.parts)
        if not files:
            raise ValueError(f"no chapter modules in {aula / 'projects'}")
        cues = [cue for path in files for cue in chapter_cues(path.read_text(encoding="utf-8"))]
        try:
            commit = subprocess.run(
                ["git", "-C", str(aula), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            commit = None
        return cls(cues, {"aula_commit": commit, "files": len(files)})

    def match(self, text: str) -> str | None:
        """Why `text` is too close to the test set, or None."""
        for sentence in sentences(text):
            if sentence in self.exact:
                return f"same sentence: {sentence!r}"
            own = grams(sentence)
            if not own:
                continue
            shared = defaultdict(int)
            hits = 0
            for gram in own:
                owners = self.index.get(gram)
                if owners:
                    hits += 1
                    for number in owners:
                        shared[number] += 1
            if hits / len(own) >= OVERLAP:
                return f"near duplicate: {sentence!r}"
            for number, count in shared.items():
                if self.sizes[number] >= MIN_WORDS - N + 1 and count / self.sizes[number] >= OVERLAP:
                    return f"contains a test sentence: {self.sentences[number]!r}"
        return None
