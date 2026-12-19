"""The training text list (issue #3): the input of the data pipeline (`python -m aula_voice.data build`).

    uv run --frozen python scripts/training_texts.py --aula ../aula --out data/texts/train.jsonl

`--language pt-BR` writes the Portuguese list. The shares are aula-style prose and headings 50%,
Common Voice Portuguese 30% (CC0, a pinned commit), examples-style narration 19% and templates 1%.
The length estimate uses eSpeak NG `pt-br` and the English seconds fit. `--language es-419` writes the Spanish
list (neutral Latin American, eSpeak NG `es-419`), with the same shares and the Common Voice Spanish sentences
at `CV_ES_COMMIT`. `--language es-419 --extra` writes the disjoint extra list. The English list does not change.
The tokens of the data build come from a local aula (`AULA_CLI`, aula#1423), not from the npm pin.

The list is the same on each run: it comes only from pinned inputs and fixed seeds.

| Source | Share of the speech | Input | License |
| --- | --- | --- | --- |
| aula-style prose | 40% | `texts/aula_style.txt` and `texts/headings.txt` (written for this repository by an LLM, Claude) and the text of aula's `docs/` and `examples/`, at the pinned aula commit | Apache-2.0 (this repository); aula is MIT |
| LibriTTS-R transcripts | 30% | `mythicinfinity/libritts_r` at a pinned revision, some shards, only the text columns | CC BY 4.0 |
| Common Voice sentences | 20% | the English `sentence-collector.txt` at a pinned commit, sentences joined into clips | CC0 |
| Narration in the style of aula's examples | 9% | `texts/aula_examples_style.txt` (written for this repository by an LLM, Claude): numbers, units, dates, versions, code and file names and math in words, inside sentences | Apache-2.0 (this repository) |
| Templates | 1% | `scripts/text_templates.py`, with a seed: a few rare readings | Apache-2.0 (this repository) |

The shares are of the estimated speech time, not of the clip count. A clip's length is estimated from
its Kokoro token count (`estimate_seconds`, fitted on Kokoro `bf_emma` on the CPU). Each clip is
estimated at 2.5-14 s, inside the pipeline's limits; a heading clip is 1 s or more. The list holds
`HOURS` of estimated speech: more than the 25 h goal, because the pipeline refuses some clips
(Whisper, length) and stops at 25 h.

Only the heading rows have `speed` (0.9, the speed at which aula speaks headings). The other rows
are at speed 1.

The rows are shuffled with a seed, so each prefix of the list (each set of shards) has the same mix.
Texts too close to the cues of aula's `projects/` (the test set) are left out here too, with the
pipeline's own rule.

The list is not committed: it holds the text of LibriTTS-R and Common Voice (data). The English
list (aula at the pinned commit) has 14,659 texts, about 27.5 h, and SHA-256
70249bb12f20b1a3b805a88ce419a10f5e9db3a884eb0cd69f9ef9ef0e5d2ab2. The Portuguese list
(`--language pt-BR`, Common Voice Portuguese at `CV_PT_COMMIT`) has 14,996 texts, 27.5 h, and
SHA-256 f6340abb4fcf1b50d3088efd1e604d5a0cafe58c5b1d6d5b89d5376d3a40ad84. The Spanish list
(`--language es-419`) has 15,248 texts, 27.5 h, and SHA-256
bc84b8654fd1a86beb5544521432308d33b02ab226afc2347132eebeaacc02af. Its extra list has 3,749 texts,
7.0 h of source, and SHA-256 f69eb704bc5f5116f709be6811cac1c12a0500970817265c0f0a3bdda298e3ce.
The Spanish collector pool is 8.70 h.
The Spanish list would be 25.24 h, short of 27.5 h. Common Voice 17 validated Spanish sentences (CC0) fill the
gap. The extra list also uses them. No validated sentence is in the collector file. The official Hugging Face
datasets moved to Mozilla Data Collective in October 2025. `CV17_ES_REVISION` pins a mirror. `fetch` checks each
file SHA-256. The prose file and the examples file are shorter than their shares, so the hours that remain are
more Common Voice sentences. The length estimate uses the old eSpeak NG
front end (`frozen_phonemes`) through the locked `espeakng-loader`: it is frozen, so that the list
stays the same. Another eSpeak NG version can change the clips.
"""

import argparse
import csv
import hashlib
import json
import random
import re
import threading
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from aula_voice.data.pins import fetch  # noqa: E402
from aula_voice.data.testset import TestSet, chapter_cues, normalize  # noqa: E402
from aula_voice.text import VOCAB, tokenize  # noqa: E402
from text_templates import templates, templates_es  # noqa: E402
from text_kinds import kind  # noqa: E402

SEED = 3
HOURS = 27.5
# The examples-style narration took most of the template share: the Whisper screen refused many
# template clips, and the narration has the same technical words inside real sentences.
SHARES = {
    "aula-style": 0.40,
    "libritts-r": 0.30,
    "common-voice": 0.20,
    "aula-examples-style": 0.09,
    "template": 0.01,
}
MIN_SECONDS = 2.5
MAX_SECONDS = 14.0
SPLIT_SHARE = 0.5
LONG_SHARE = 0.25
LONG_TARGET = (9.0, 13.5)
# Headings: one per clip, at the speed aula speaks them. The pipeline keeps clips of 1 s or more.
HEADING_SPEED = 0.9
HEADING_MIN_SECONDS = 1.0
HEADING_COUNT = 700

ROOT = Path(__file__).resolve().parent.parent
PROSE = ROOT / "texts" / "aula_style.txt"
EXAMPLES_STYLE = ROOT / "texts" / "aula_examples_style.txt"
HEADINGS = ROOT / "texts" / "headings.txt"

# aula: its docs and examples are the owner's own text (MIT). Its `projects/` are the test set.
AULA_COMMIT = "290347a86692ac69e0370aba99235c175128953a"

# Common Voice (CC0): the English sentences of the sentence collector.
CV_COMMIT = "b61aa38268f02eaca2ad0e9ab05eb0ad4b3de6c5"
CV_URL = (
    f"https://raw.githubusercontent.com/common-voice/common-voice/{CV_COMMIT}/server/data/en/sentence-collector.txt"
)
CV_SHA256 = "31ac8e200449ebd7aee4a8c6bd16d4dafd076cf11f7c3efe1035f0283712d136"

# Common Voice Portuguese (CC0): the sentence collector. 31,187 plain sentences of 4 or more words.
CV_PT_COMMIT = "5a4c810093f785121d45fe2f6c6b034042a1b1b4"
CV_PT_URL = (
    "https://raw.githubusercontent.com/common-voice/common-voice/"
    f"{CV_PT_COMMIT}/server/data/pt/sentence-collector.txt"
)
CV_PT_SHA256 = "bdabc8258ab0955aada07f75f31fae9fad8b1ca5d40899b92074610bb5aed13d"

# The Portuguese list (issue #165, step 3). LibriTTS-R is English, so its share is not here.
PT_SHARES = {
    "aula-style": 0.50,
    "common-voice": 0.30,
    "aula-examples-style": 0.19,
    "template": 0.01,
}
PT_PROSE = ROOT / "texts" / "pt-br" / "aula_style.txt"
PT_EXAMPLES = ROOT / "texts" / "pt-br" / "aula_examples_style.txt"
PT_HEADINGS = ROOT / "texts" / "pt-br" / "headings.txt"

# Common Voice Spanish (CC0): the sentence collector. 10,373 plain sentences of 4 or more words.
CV_ES_COMMIT = "d15442953b85ff96132351786332eaa4b6b75f49"
CV_ES_URL = (
    "https://raw.githubusercontent.com/common-voice/common-voice/"
    f"{CV_ES_COMMIT}/server/data/es/sentence-collector.txt"
)
CV_ES_SHA256 = "0a125f0d1cd892c5d727abb8006f5fb964ef9fe1e41bdf4afd3c4b845c47286b"

# Common Voice 17 Spanish validated sentences (CC0): a mirror at a fixed revision. The official
# Hugging Face datasets moved to Mozilla Data Collective in October 2025. The file is 150,757,791 bytes.
CV17_ES_REPO = "fsicoli/common_voice_17_0"
CV17_ES_REVISION = "8262c16bf297c87a9cd88c51997c4758ed7a8ba2"
CV17_ES_URL = (
    f"https://huggingface.co/datasets/{CV17_ES_REPO}/resolve/"
    f"{CV17_ES_REVISION}/transcript/es/validated_sentences.tsv"
)
CV17_ES_SHA256 = "ed3e82f04cd271ee061f81cd70108d33ea2cfb793f5ceadc0b4f42fe1fecb4ac"
# The validated pool is far larger than the hours taken from it (the gap-fill and the extra list).
# Only the first this many sentences of the seeded order are packed: about 24 h of clips, and the
# list stays the same on each run. Packing the whole file would phonemize a million sentences.
CV17_ES_LIMIT = 20_000

# The Spanish list (issue #173, step 3). LibriTTS-R is English, so its share is not here.
ES_SHARES = {
    "aula-style": 0.50,
    "common-voice": 0.30,
    "aula-examples-style": 0.19,
    "template": 0.01,
}
ES_PROSE = ROOT / "texts" / "es-419" / "aula_style.txt"
ES_EXAMPLES = ROOT / "texts" / "es-419" / "aula_examples_style.txt"
ES_HEADINGS = ROOT / "texts" / "es-419" / "headings.txt"

# LibriTTS-R (CC BY 4.0): only the text columns of some shards, from many speakers and books.
LIBRITTS_REPO = "mythicinfinity/libritts_r"
LIBRITTS_REVISION = "0d1718db351207d5a493135a62d5ed8cc4733830"
LIBRITTS_SHARDS = [
    "data/train.clean.100/train.clean.100-00000-of-00018.parquet",
    "data/train.clean.100/train.clean.100-00009-of-00018.parquet",
    "data/train.clean.360/train.clean.360-00000-of-00062.parquet",
    "data/train.clean.360/train.clean.360-00020-of-00062.parquet",
    "data/train.clean.360/train.clean.360-00040-of-00062.parquet",
    "data/train.clean.360/train.clean.360-00060-of-00062.parquet",
]

# FROZEN: used only to pack the frozen text list; not a front end.
#
# The length estimate of the list counts the tokens of the old eSpeak NG front end (a port of
# aula's old `phonemize.ts`, before misaki). The list and its SHA-256 come from these counts, so
# they stay. The data pipeline and everything else take their tokens from aula (`aula tokens`).

_MARKS = ';:,!?¡¿—…"«»“”(){}[]'
# A full stop is punctuation, but not a decimal point between digits.
_PUNCTUATION = re.compile(r"(?:\s*(?:[" + re.escape(_MARKS) + r"]|\.(?!\d)|(?<!\d)\.)+\s*)+")
_CURRENCIES = {"$": ("dollar", "dollars"), "€": ("euro", "euros"), "£": ("pound", "pounds")}
_AMOUNT = re.compile(r"([$€£])?(\d{1,3}(?:,\d{3})+(?!\d)|\d+)(\.\d+)?(\s+(?:thousand|million|billion|trillion)\b)?")


def read_numbers(text: str) -> str:
    """`text` with each number read as one: no thousands separators, and the currency after the
    number ("$250,000" is "250000 dollars"), as eSpeak NG reads it."""

    def replace(match: re.Match) -> str:
        sign, whole, decimals, scale = match.group(1), match.group(2), match.group(3) or "", match.group(4) or ""
        number = whole.replace(",", "") + decimals + scale
        names = _CURRENCIES.get(sign) if sign else None
        if not names:
            return number
        return f"{number} {names[0] if number == '1' else names[1]}"

    return _AMOUNT.sub(replace, text)


_espeak_lock = threading.Lock()
_backends: dict = {}


def espeak_voice(language: str | None) -> str:
    """The eSpeak NG voice of a language. English is `en-gb`. Portuguese is `pt-br`. Spanish is `es-419`."""
    if language in (None, "en", "en-GB", "en-gb"):
        return "en-gb"
    if language in ("pt", "pt-BR", "pt-br"):
        return "pt-br"
    if language == "es-419":
        return "es-419"
    raise ValueError(f"unknown language {language}")


def _espeak(text: str, language: str = "en-gb") -> str:
    """eSpeak NG phonemes of `text` (a piece with no punctuation), with stress marks.
    `language` is an eSpeak voice: `en-gb`, `pt-br` or `es-419`."""
    with _espeak_lock:
        backend = _backends.get(language)
        if backend is None:
            import espeakng_loader
            from phonemizer.backend import EspeakBackend
            from phonemizer.backend.espeak.wrapper import EspeakWrapper

            EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
            EspeakWrapper.set_library(espeakng_loader.get_library_path())
            backend = EspeakBackend(language, with_stress=True, preserve_punctuation=False)
            _backends[language] = backend
        return " ".join(backend.phonemize([text], strip=True)[0].split())


def frozen_phonemes(text: str, language: str = "en-gb") -> str:
    """The eSpeak NG phonemes of `text`, for the length estimate. English (`en-gb`) is the old
    front end of the frozen English list. Portuguese (`pt-br` or `pt-BR`) uses eSpeak NG `pt-br`
    and Spanish (`es-419`) uses eSpeak NG `es-419`, from the locked `espeakng-loader`. The seconds
    fit stays the English one."""
    voice = espeak_voice(language)
    pieces: list[str] = []
    at = 0
    trimmed = read_numbers(text.strip())
    for match in _PUNCTUATION.finditer(trimmed):
        if match.start() > at:
            pieces.append(_espeak(trimmed[at : match.start()], voice))
        pieces.append(match.group(0))
        at = match.end()
    if at < len(trimmed):
        pieces.append(_espeak(trimmed[at:], voice))
    return "".join(p for p in "".join(pieces) if p in VOCAB).strip()


# Kokoro `bf_emma` at speed 1, on the CPU: seconds = A + tokens / B (tokens: Kokoro's ids of the
# text, with stress marks, spaces and punctuation; no pads). Fitted by scripts/text_report.py --fit.
A_SECONDS = 0.96
B_TOKENS_PER_SECOND = 19.3


def estimate_seconds(tokens: int) -> float:
    """Seconds for a token count. The fit is Kokoro `bf_emma` (`A_SECONDS`, `B_TOKENS_PER_SECOND`).
    Portuguese and Spanish use the same fit. A wrong estimate only changes how many texts are left over."""
    return A_SECONDS + tokens / B_TOKENS_PER_SECOND


_seconds_cache: dict[str, float] = {}


def seconds(text: str, language: str = "en-gb") -> float:
    key = text if language in (None, "en-gb") else f"{language}\0{text}"
    if key not in _seconds_cache:
        _seconds_cache[key] = estimate_seconds(len(tokenize(frozen_phonemes(text, language))))
    return _seconds_cache[key]


SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE_END.split(text.strip()) if s.strip()]


def pack(
    sentences: list[str],
    rng: random.Random,
    low=MIN_SECONDS,
    high=MAX_SECONDS,
    target=(3.0, 11.0),
    language: str = "en-gb",
):
    """Join consecutive sentences into clips of `low`-`high` estimated seconds. Each clip draws a target
    length; a sentence longer than `high` alone is dropped. `language` is the length estimate."""
    clips, current, length = [], [], 0.0
    goal = rng.uniform(*target)
    for sentence in sentences:
        own = seconds(sentence, language)
        if own > high:
            if current and length >= low:
                clips.append(" ".join(current))
            current, length = [], 0.0
            continue
        if current and (length + own > high or length >= goal):
            if length >= low:
                clips.append(" ".join(current))
            current, length, goal = [], 0.0, rng.uniform(*target)
        current.append(sentence)
        length = seconds(" ".join(current), language)
    if current and low <= length <= high:
        clips.append(" ".join(current))
    return clips


# --- aula-style prose -------------------------------------------------------------------------------


def llm_prose(rng: random.Random, path: Path = PROSE, language: str = "en-gb") -> list[str]:
    """`texts/aula_style.txt` or `texts/aula_examples_style.txt`: one paragraph per line; `#` lines
    are batch (or chapter) names. A paragraph is one
    clip if its length fits, else it is cut at sentences. Short paragraphs join the next one.

    aula's paragraph cues are mostly 10-16 s, so at `LONG_SHARE` of the lines a long clip starts: that
    line and the next lines of the same batch (the same topic), joined up to a length drawn in
    `LONG_TARGET`. Of the other paragraphs with more than one sentence, `SPLIT_SHARE` are cut into
    short clips, so the clips are of many lengths."""
    batches: list[list[str]] = [[]]
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("#"):
            batches.append([])
        elif line:
            batches[-1].append(line)
    clips = []
    for lines in batches:
        clips.extend(prose_clips(lines, rng, language))
    return clips


def prose_clips(lines: list[str], rng: random.Random, language: str = "en-gb") -> list[str]:
    clips, short = [], []
    at = 0
    while at < len(lines):
        if rng.random() < LONG_SHARE:
            goal = rng.uniform(*LONG_TARGET)
            end = at + 1
            while end < len(lines) and seconds(" ".join(lines[at:end]), language) < goal:
                if seconds(" ".join(lines[at : end + 1]), language) > MAX_SECONDS:
                    break
                end += 1
            joined = " ".join(lines[at:end])
            if end > at + 1 and LONG_TARGET[0] <= seconds(joined, language) <= MAX_SECONDS:
                clips.append(joined)
                at = end
                continue
        line = lines[at]
        at += 1
        sentences = split_sentences(line)
        length = seconds(line, language)
        if length < MIN_SECONDS:
            short.extend(sentences)
            if seconds(" ".join(short), language) >= MIN_SECONDS:
                clips.extend(pack(short, rng, language=language))
                short = []
        elif len(sentences) > 1 and rng.random() < SPLIT_SHARE:
            clips.extend(pack(sentences, rng, target=(2.5, 5.0), language=language))
        elif length <= MAX_SECONDS:
            clips.append(line)
        else:
            clips.extend(pack(sentences, rng, language=language))
    return clips


def git_show(aula: Path, path: str) -> str:
    return subprocess.run(
        ["git", "-C", str(aula), "show", f"{AULA_COMMIT}:{path}"], capture_output=True, text=True, check=True
    ).stdout


def git_files(aula: Path, folder: str) -> list[str]:
    out = subprocess.run(
        ["git", "-C", str(aula), "ls-tree", "-r", "--name-only", AULA_COMMIT, folder],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return sorted(out.split())


# Inline code that reads well aloud: names, commands, flags and file names, not expressions.
SPEAKABLE_CODE = re.compile(r"^[A-Za-z0-9 ._@/+-]+$")


def markdown_paragraphs(source: str) -> list[str]:
    """The prose of a Markdown file: paragraphs and list items, without code blocks, tables, headings
    and HTML. Links keep their text. Inline code stays (without its backticks) if it is speakable;
    a paragraph with other inline code is dropped."""
    out, block, fenced = [], [], False

    def flush():
        if block:
            out.append(" ".join(block))
            block.clear()

    for raw in source.splitlines():
        line = raw.strip()
        if line.startswith("```"):
            fenced = not fenced
            flush()
            continue
        if fenced or not line or line.startswith(("#", "|", "<", ">")):
            flush()
            continue
        item = re.match(r"^(?:[-*]|\d+\.)\s+(.*)$", line)
        if item:
            flush()
            line = item.group(1)
        block.append(line)
    flush()
    paragraphs = []
    for text in out:
        text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
        text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
        text = re.sub(r"\*\*|__", "", text)
        codes = re.findall(r"`+([^`]*)`+", text)
        if any(not SPEAKABLE_CODE.match(c.strip()) or len(c) > 30 for c in codes):
            continue
        text = re.sub(r"`+([^`]*)`+", r"\1", text)
        if re.search(r"https?:|[{}<>=$\\~|*_]", text):
            continue
        paragraphs.append(" ".join(text.split()))
    return paragraphs


def aula_text(aula: Path, rng: random.Random) -> tuple[list[str], list[str]]:
    """Clips from aula's `docs/` (Markdown prose) and `examples/` (chapter cues)."""
    docs = []
    for path in git_files(aula, "docs"):
        if path.endswith(".md"):
            for paragraph in markdown_paragraphs(git_show(aula, path)):
                docs.extend(pack(split_sentences(paragraph), rng))
    examples = []
    for path in git_files(aula, "examples"):
        if path.endswith(".ts") and "/node_modules/" not in path:
            for cue in chapter_cues(git_show(aula, path)):
                examples.extend(pack(split_sentences(cue), rng))
    return docs, examples


# --- LibriTTS-R and Common Voice --------------------------------------------------------------------


def libritts(cache: Path, rng: random.Random) -> list[str]:
    """Utterances in book order; short ones join the next utterances of the same chapter."""
    rows = []
    for shard in LIBRITTS_SHARDS:
        local = cache / "libritts-r" / LIBRITTS_REVISION / (Path(shard).stem + ".jsonl")
        if not local.exists():
            import pyarrow.parquet as pq
            from huggingface_hub import HfFileSystem

            path = f"datasets/{LIBRITTS_REPO}@{LIBRITTS_REVISION}/{shard}"
            print(f"reading the text of {path}", flush=True)
            with HfFileSystem().open(path, block_size=1 << 20) as stream:
                table = pq.ParquetFile(stream).read(columns=["id", "chapter_id", "text_normalized"])
            local.parent.mkdir(parents=True, exist_ok=True)
            local.write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in table.to_pylist()), encoding="utf-8"
            )
        rows.extend(json.loads(line) for line in local.read_text(encoding="utf-8").splitlines())
    rows.sort(key=lambda r: r["id"])
    clips = []
    chapter, sentences = None, []
    for row in rows:
        text = " ".join(re.sub(r"[\[\]]", "", row["text_normalized"]).split())
        if not re.search(r"[A-Za-z]", text):
            continue
        if row["chapter_id"] != chapter:
            clips.extend(pack(sentences, rng, target=(2.5, 7.0)))
            chapter, sentences = row["chapter_id"], []
        sentences.append(text)
    clips.extend(pack(sentences, rng, target=(2.5, 7.0)))
    return clips


CV_GOOD = re.compile(r"^[A-Za-z0-9 ,.'?!;:\"()-]+$")
# Portuguese sentences keep accents. A curly quote or a rare letter is left out, as a non-plain
# English sentence is left out.
CV_PT_GOOD = re.compile(r"^[0-9A-Za-zÀ-ÖØ-öø-ÿ ,.'?!;:\"()-]+$")
# Spanish sentences keep accents and the inverted question and exclamation marks.
CV_ES_GOOD = re.compile(r"^[0-9A-Za-zÀ-ÖØ-öø-ÿ¿¡ ,.'?!;:\"()-]+$")


def common_voice(cache: Path, rng: random.Random) -> list[str]:
    """Sentences of 4 or more words, plain characters only, in a seeded order, joined into clips."""
    path = fetch(CV_URL, cache / "cv-sentence-collector.txt", CV_SHA256)
    lines = path.read_text(encoding="utf-8").splitlines()
    sentences = sorted({" ".join(s.split()) for s in lines if CV_GOOD.match(s.strip()) and len(s.split()) >= 4})
    sentences = [s if s[-1] in ".?!" else s + "." for s in sentences]
    rng.shuffle(sentences)
    return pack(sentences, rng, target=(2.5, 7.0))


def common_voice_pt(cache: Path, rng: random.Random) -> list[str]:
    """Portuguese sentences of 4 or more words, in a seeded order, joined into clips."""
    path = fetch(CV_PT_URL, cache / "cv-pt-sentence-collector.txt", CV_PT_SHA256)
    lines = path.read_text(encoding="utf-8").splitlines()
    sentences = sorted({" ".join(s.split()) for s in lines if CV_PT_GOOD.match(s.strip()) and len(s.split()) >= 4})
    sentences = [s if s[-1] in ".?!" else s + "." for s in sentences]
    rng.shuffle(sentences)
    return pack(sentences, rng, target=(2.5, 7.0), language="pt-br")


def common_voice_es(cache: Path, rng: random.Random) -> list[str]:
    """Spanish sentences of 4 or more words, in a seeded order, joined into clips."""
    path = fetch(CV_ES_URL, cache / "cv-es-sentence-collector.txt", CV_ES_SHA256)
    lines = path.read_text(encoding="utf-8").splitlines()
    sentences = sorted({" ".join(s.split()) for s in lines if CV_ES_GOOD.match(s.strip()) and len(s.split()) >= 4})
    sentences = [s if s[-1] in ".?!" else s + "." for s in sentences]
    rng.shuffle(sentences)
    return pack(sentences, rng, target=(2.5, 7.0), language="es-419")


def clean_cv17(sentence: str) -> str:
    """A Common Voice 17 sentence with its spaced punctuation joined: "Hola , ¿ cómo estás ? ." is
    "Hola, ¿cómo estás?.". Spaces collapse. Surrounding quotes go. The result is the same on each run."""
    text = " ".join(sentence.split())
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    text = re.sub(r"([¿¡])\s+", r"\1", text)
    return text.strip().strip("\"'").strip()


def common_voice_validated_es(cache: Path, rng: random.Random) -> list[str]:
    """Validated Common Voice 17 Spanish sentences, in a seeded order, joined into clips. A sentence is
    kept if its clip count is positive, it passes `CV_ES_GOOD` with 4 or more words, and its
    `normalize` form is not in the collector file. Callers pass `Random(SEED + 11)`. Only the first
    `CV17_ES_LIMIT` sentences of the seeded order are packed."""
    path = fetch(CV17_ES_URL, cache / "cv17-es-validated-sentences.tsv", CV17_ES_SHA256)
    collector = fetch(CV_ES_URL, cache / "cv-es-sentence-collector.txt", CV_ES_SHA256)
    seen = {normalize(line) for line in collector.read_text(encoding="utf-8").splitlines() if line.strip()}
    sentences = set()
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t")
        next(reader, None)
        for row in reader:
            if len(row) < 6:
                continue
            try:
                clips = int(row[5])
            except ValueError:
                continue
            if clips <= 0:
                continue
            sentence = clean_cv17(row[1])
            if len(sentence.split()) < 4 or not CV_ES_GOOD.match(sentence):
                continue
            if normalize(sentence) in seen:
                continue
            sentences.add(sentence)
    sentences = sorted(sentences)
    sentences = [s if s[-1] in ".?!" else s + "." for s in sentences]
    rng.shuffle(sentences)
    return pack(sentences[:CV17_ES_LIMIT], rng, target=(2.5, 7.0), language="es-419")


# --- The list ---------------------------------------------------------------------------------------


def take(
    clips: list[str],
    budget: float,
    seen: set[str],
    testset: TestSet,
    refused: Counter,
    source: str,
    speed: float = 1.0,
    low: float = MIN_SECONDS,
    language: str = "en-gb",
):
    """Clips in order until `budget` seconds; repeats, test-set matches and clips outside
    `low`-`MAX_SECONDS` at `speed` are skipped. `language` is the length estimate."""
    out, total = [], 0.0
    for text in clips:
        if total >= budget:
            break
        key = normalize(text)
        if key in seen:
            refused[source + ": repeat"] += 1
            continue
        if testset.match(text):
            refused[source + ": test set"] += 1
            continue
        length = seconds(text, language) / speed
        if not low <= length <= MAX_SECONDS:
            refused[source + ": length"] += 1
            continue
        seen.add(key)
        out.append(text)
        total += length
    return out, total


def headings(rng: random.Random, path: Path = HEADINGS) -> list[str]:
    """One heading per line. A heading without a final mark gets a period, as aula reads it. In a
    seeded order: the list takes the first `HEADING_COUNT`. English reads `texts/headings.txt`."""
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = " ".join(line.split())
        if line and not line.startswith("#"):
            out.append(line if line[-1] in ".?!" else line + ".")
    rng.shuffle(out)
    return out


def write_portuguese(args) -> None:
    """The Portuguese list: the same hours, seeds and clip lengths as English, with the Portuguese
    sources and the `pt-br` length estimate."""
    language = "pt-br"
    cache = args.cache or args.out.parent / "sources"
    testset = TestSet.from_aula(args.aula)
    goal = HOURS * 3600
    seen: set[str] = set()
    refused: Counter = Counter()
    rows, totals = [], {}

    prose = llm_prose(random.Random(SEED + 1), PT_PROSE, language)
    random.Random(SEED + 2).shuffle(prose)
    budget = PT_SHARES["aula-style"] * goal
    parts = (
        ("aula-heading", headings(random.Random(SEED + 8), PT_HEADINGS)[:HEADING_COUNT], HEADING_SPEED, HEADING_MIN_SECONDS),
        ("aula-style", prose, 1.0, MIN_SECONDS),
    )
    for source, clips, speed, low in parts:
        kept, total = take(clips, budget, seen, testset, refused, source, speed, low, language)
        budget -= total
        totals[source] = total
        rows += [(source, text, speed) for text in kept]

    cv_clips = common_voice_pt(cache, random.Random(SEED + 4))
    examples = llm_prose(random.Random(SEED + 9), PT_EXAMPLES, language)
    random.Random(SEED + 10).shuffle(examples)
    named = (
        ("common-voice", cv_clips),
        ("aula-examples-style", examples),
        ("template", templates(random.Random(SEED + 5))),
    )
    for source, clips in named:
        kept, total = take(clips, PT_SHARES[source] * goal, seen, testset, refused, source, language=language)
        totals[source] = total
        rows += [(source, text, 1.0) for text in kept]
    # The prose and the examples file are shorter than their shares. The hours that are left
    # come from more Common Voice sentences, so the list is still longer than the 25 h build.
    gap = goal - sum(totals.values())
    if gap > 0:
        quiet: Counter = Counter()
        kept, total = take(cv_clips, gap, seen, testset, quiet, "common-voice", language=language)
        for key, count in quiet.items():
            if not key.endswith(": repeat"):
                refused[key] += count
        totals["common-voice"] += total
        rows += [("common-voice", text, 1.0) for text in kept]

    random.Random(SEED + 7).shuffle(rows)
    numbers = Counter()
    lines = []
    for source, text, speed in rows:
        numbers[source] += 1
        row = {"id": f"{source}-{numbers[source]:05d}", "source": source, "text": text}
        if speed != 1.0:
            row["speed"] = speed
        lines.append(json.dumps(row, ensure_ascii=False))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary = {
        "clips": len(rows),
        "estimated_hours": round(sum(totals.values()) / 3600, 2),
        "per_source": {s: {"clips": numbers[s], "hours": round(totals[s] / 3600, 2)} for s in totals},
        "left_out": dict(sorted(refused.items())),
        "sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(),
    }
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    print(f"{len(rows)} texts in {args.out}")


def write_spanish(args) -> None:
    """The Spanish list: the same hours, seeds and clip lengths as Portuguese, with the Spanish
    sources and the `es-419` length estimate. Validated Common Voice 17 sentences fill the gap
    after the collector pool."""
    language = "es-419"
    cache = args.cache or args.out.parent / "sources"
    testset = TestSet.from_aula(args.aula)
    goal = HOURS * 3600
    seen: set[str] = set()
    refused: Counter = Counter()
    rows, totals = [], {}

    prose = llm_prose(random.Random(SEED + 1), ES_PROSE, language)
    random.Random(SEED + 2).shuffle(prose)
    budget = ES_SHARES["aula-style"] * goal
    parts = (
        ("aula-heading", headings(random.Random(SEED + 8), ES_HEADINGS)[:HEADING_COUNT], HEADING_SPEED, HEADING_MIN_SECONDS),
        ("aula-style", prose, 1.0, MIN_SECONDS),
    )
    for source, clips, speed, low in parts:
        kept, total = take(clips, budget, seen, testset, refused, source, speed, low, language)
        budget -= total
        totals[source] = total
        rows += [(source, text, speed) for text in kept]

    cv_clips = common_voice_es(cache, random.Random(SEED + 4))
    examples = llm_prose(random.Random(SEED + 9), ES_EXAMPLES, language)
    random.Random(SEED + 10).shuffle(examples)
    named = (
        ("common-voice", cv_clips),
        ("aula-examples-style", examples),
        ("template", templates_es(random.Random(SEED + 5))),
    )
    for source, clips in named:
        kept, total = take(clips, ES_SHARES[source] * goal, seen, testset, refused, source, language=language)
        totals[source] = total
        rows += [(source, text, 1.0) for text in kept]
    # The prose and the examples file are shorter than their shares. The hours that are left
    # come from more Common Voice sentences, so the list is still longer than the 25 h build.
    gap = goal - sum(totals.values())
    if gap > 0:
        quiet: Counter = Counter()
        kept, total = take(cv_clips, gap, seen, testset, quiet, "common-voice", language=language)
        for key, count in quiet.items():
            if not key.endswith(": repeat"):
                refused[key] += count
        totals["common-voice"] += total
        rows += [("common-voice", text, 1.0) for text in kept]
    # The collector pool is short for Spanish (8.70 h). The validated pool fills what is left.
    # The collector fill above comes first. The validated fill uses seed SEED + 11.
    gap = goal - sum(totals.values())
    if gap > 0:
        quiet = Counter()
        validated = common_voice_validated_es(cache, random.Random(SEED + 11))
        kept, total = take(validated, gap, seen, testset, quiet, "common-voice", language=language)
        for key, count in quiet.items():
            if not key.endswith(": repeat"):
                refused[key] += count
        totals["common-voice"] += total
        rows += [("common-voice", text, 1.0) for text in kept]

    random.Random(SEED + 7).shuffle(rows)
    numbers = Counter()
    lines = []
    for source, text, speed in rows:
        numbers[source] += 1
        row = {"id": f"{source}-{numbers[source]:05d}", "source": source, "text": text}
        if speed != 1.0:
            row["speed"] = speed
        lines.append(json.dumps(row, ensure_ascii=False))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary = {
        "clips": len(rows),
        "estimated_hours": round(sum(totals.values()) / 3600, 2),
        "per_source": {s: {"clips": numbers[s], "hours": round(totals[s] / 3600, 2)} for s in totals},
        "left_out": dict(sorted(refused.items())),
        "sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(),
    }
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    print(f"{len(rows)} texts in {args.out}")


def take_extra(clips: list[str], main_texts, budget_seconds: float) -> tuple[list[str], float]:
    """Clips in order until `budget_seconds`, skipping main-list texts and repeats. A clip that
    would pass the budget stops the selection. Lengths are the `es-419` estimate."""
    seen = {normalize(text) for text in main_texts}
    out, total = [], 0.0
    for text in clips:
        key = normalize(text)
        if key in seen:
            continue
        length = seconds(text, "es-419")
        if total + length > budget_seconds:
            break
        seen.add(key)
        out.append(text)
        total += length
    return out, total


def write_spanish_extra(args) -> None:
    """The disjoint Spanish extra list: validated Common Voice 17 clips with no main-list text.
    The source hours are `--extra-hours` (default 7.0), so the data build refusals leave about 5 h."""
    cache = args.cache or args.out.parent / "sources"
    main_texts = [
        json.loads(line)["text"]
        for line in args.main.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    clips = common_voice_validated_es(cache, random.Random(SEED + 11))
    texts, total = take_extra(clips, main_texts, args.extra_hours * 3600)
    lines = [
        json.dumps(
            {"id": f"common-voice-{n:05d}", "source": "common-voice", "text": text},
            ensure_ascii=False,
        )
        for n, text in enumerate(texts, 1)
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    summary = {
        "clips": len(texts),
        "estimated_hours": round(total / 3600, 2),
        "sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(),
    }
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    print(f"{len(texts)} texts in {args.out}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--aula", type=Path, help=f"a clone of aula that has commit {AULA_COMMIT}")
    parser.add_argument("--out", type=Path, help="the list file (default: data/texts/train.jsonl, "
                                                   "data/texts/extra-es-419.jsonl with --extra)")
    parser.add_argument("--cache", type=Path, help="where the downloaded sources go (default: next to --out)")
    parser.add_argument("--language", default=None,
                        help="pt-BR writes the Portuguese list, es-419 writes the Spanish list. "
                             "The default is English.")
    parser.add_argument("--extra", action="store_true",
                        help="with --language es-419: write the disjoint extra list")
    parser.add_argument("--extra-hours", type=float, default=7.0,
                        help="source hours for --extra (default: 7.0)")
    parser.add_argument("--main", type=Path, default=Path("data/texts/train-es-419.jsonl"),
                        help="the Spanish main list, for --extra (default: data/texts/train-es-419.jsonl)")
    args = parser.parse_args(argv)
    if args.out is None:
        args.out = Path("data/texts/extra-es-419.jsonl") if args.extra else Path("data/texts/train.jsonl")
    if args.extra and args.language != "es-419":
        raise SystemExit("--extra needs --language es-419")
    if args.language in ("pt-BR", "pt-br", "pt"):
        if args.aula is None:
            parser.error("--aula is required for the Portuguese list")
        write_portuguese(args)
        return
    if args.language == "es-419":
        if args.extra:
            write_spanish_extra(args)
        else:
            if args.aula is None:
                parser.error("--aula is required for the Spanish list")
            write_spanish(args)
        return
    if args.language not in (None, "en", "en-GB", "en-gb"):
        raise SystemExit(f"unknown language {args.language}")
    if args.aula is None:
        parser.error("--aula is required for the English list")
    cache = args.cache or args.out.parent / "sources"
    testset = TestSet.from_aula(args.aula)
    goal = HOURS * 3600
    seen: set[str] = set()
    refused: Counter = Counter()
    rows, totals = [], {}

    # The "aula-style" share: the headings (at the heading speed), the owner's text, then the LLM prose.
    docs, examples = aula_text(args.aula, random.Random(SEED))
    prose = llm_prose(random.Random(SEED + 1))
    random.Random(SEED + 2).shuffle(prose)
    budget = SHARES["aula-style"] * goal
    parts = (
        ("aula-heading", headings(random.Random(SEED + 8))[:HEADING_COUNT], HEADING_SPEED, HEADING_MIN_SECONDS),
        ("aula-docs", docs, 1.0, MIN_SECONDS),
        ("aula-examples", examples, 1.0, MIN_SECONDS),
        ("aula-style", prose, 1.0, MIN_SECONDS),
    )
    for source, clips, speed, low in parts:
        kept, total = take(clips, budget, seen, testset, refused, source, speed, low)
        budget -= total
        totals[source] = total
        rows += [(source, t, speed) for t in kept]

    sources = (
        ("libritts-r", lambda: libritts(cache, random.Random(SEED + 3))),
        ("common-voice", lambda: common_voice(cache, random.Random(SEED + 4))),
        ("aula-examples-style", lambda: llm_prose(random.Random(SEED + 9), EXAMPLES_STYLE)),
        ("template", lambda: templates(random.Random(SEED + 5))),
    )
    for source, make in sources:
        clips = make()
        if source == "libritts-r":
            random.Random(SEED + 6).shuffle(clips)
        if source == "aula-examples-style":
            random.Random(SEED + 10).shuffle(clips)
        kept, total = take(clips, SHARES[source] * goal, seen, testset, refused, source)
        totals[source] = total
        rows += [(source, t, 1.0) for t in kept]

    random.Random(SEED + 7).shuffle(rows)
    numbers = Counter()
    lines = []
    for source, text, speed in rows:
        numbers[source] += 1
        row = {"id": f"{source}-{numbers[source]:05d}", "source": source, "text": text}
        if speed != 1.0:
            row["speed"] = speed
        lines.append(json.dumps(row))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary = {
        "clips": len(rows),
        "estimated_hours": round(sum(totals.values()) / 3600, 2),
        "per_source": {s: {"clips": numbers[s], "hours": round(totals[s] / 3600, 2)} for s in totals},
        "left_out": dict(sorted(refused.items())),
        # The kinds of issue #183 (scripts/text_kinds.py); scripts/intonation_texts.py adds the missing ones.
        "kinds": dict(Counter(kind(text) for _, text, _ in rows).most_common()),
    }
    print(json.dumps(summary, indent=1))
    print(f"{len(rows)} texts in {args.out}")


if __name__ == "__main__":
    main()
