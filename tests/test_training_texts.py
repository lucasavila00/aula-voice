"""The parts of the training text list (scripts/training_texts.py) that need no download."""

import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from text_templates import templates  # noqa: E402
from training_texts import (  # noqa: E402
    EXAMPLES_STYLE,
    HEADING_COUNT,
    MAX_SECONDS,
    MIN_SECONDS,
    PROSE,
    headings,
    markdown_paragraphs,
    pack,
    seconds,
)


def test_headings_are_short_and_different():
    rows = headings(random.Random(0))
    assert len(rows) >= HEADING_COUNT
    assert len({r.lower() for r in rows}) == len(rows)
    assert all(2 <= len(r.split()) <= 6 and r[-1] in ".?!" for r in rows)


def test_templates_are_the_same_for_a_seed_and_all_different():
    first = templates(random.Random(5), 500)
    assert first == templates(random.Random(5), 500)
    assert len(set(first)) == 500
    assert first != templates(random.Random(6), 500)


def test_pack_keeps_the_clips_in_the_length_window():
    sentences = ["The engine draws one frame.", "Then it saves the frame as a PNG file."] * 20
    clips = pack(sentences, random.Random(0))
    assert clips
    assert all(MIN_SECONDS <= seconds(c) <= MAX_SECONDS for c in clips)


def test_markdown_keeps_prose_and_drops_code_and_tables():
    source = "\n".join(
        [
            "# Title",
            "Run `aula check` on the [project](./x.md) folder.",
            "",
            "| a | b |",
            "```sh",
            "aula preview projects/x",
            "```",
            "- A list item with `x = 1` is dropped.",
            "- A list item is kept.",
        ]
    )
    assert markdown_paragraphs(source) == ["Run aula check on the project folder.", "A list item is kept."]


def test_the_prose_file_has_no_markdown():
    lines = [line for line in PROSE.read_text(encoding="utf-8").splitlines() if not line.startswith("#")]
    assert len(lines) > 5000
    assert not any(c in line for line in lines for c in "`*|<>{}\\")


def test_the_examples_style_file_is_spoken_text():
    lines = [line for line in EXAMPLES_STYLE.read_text(encoding="utf-8").splitlines() if not line.startswith("#")]
    assert len(lines) > 1000
    assert all(re.fullmatch(r"[A-Za-z ,.?!;:'\-]+", line) for line in lines)
