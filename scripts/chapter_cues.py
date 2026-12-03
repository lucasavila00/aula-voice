"""The cues of an aula chapter module: its heading, then one cue per paragraph (its `say` texts joined).

    uv run --frozen python scripts/chapter_cues.py ../aula/projects/<project>/<chapter>.ts

A plain-text reading of the TypeScript source, good enough to get the spoken text.
"""

import json
import re
import sys
from pathlib import Path

SAY = re.compile(r"\bsay`((?:[^`\\]|\\.)*)`")
PARAGRAPH = re.compile(r"\bparagraph`")
HEADING = re.compile(r"\bheading:\s*\"((?:[^\"\\]|\\.)*)\"")


def cues(source: str) -> list[str]:
    out = [m.group(1) for m in HEADING.finditer(source)]
    for part in PARAGRAPH.split(source)[1:]:
        said = " ".join(m.group(1) for m in SAY.finditer(part))
        if said:
            out.append(said)
    return out


if __name__ == "__main__":
    print(json.dumps(cues(Path(sys.argv[1]).read_text(encoding="utf-8")), ensure_ascii=False, indent=1))
