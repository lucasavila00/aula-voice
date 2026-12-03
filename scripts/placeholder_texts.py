"""A placeholder text list for the data pipeline, to test it before issue #3 picks the real text.

    uv run --frozen python scripts/placeholder_texts.py data/texts/placeholder.jsonl

Common Voice sentences (CC0; pairs of them, so a clip lasts more than 2 s) and LibriTTS-R
transcripts (CC BY 4.0; one Parquet shard, only its text column), from pinned revisions, mixed
half and half in a seeded order.
"""

import json
import random
import sys
from pathlib import Path

from aula_voice.data.pins import fetch

CV_COMMIT = "b61aa38268f02eaca2ad0e9ab05eb0ad4b3de6c5"
CV_URL = (
    f"https://raw.githubusercontent.com/common-voice/common-voice/{CV_COMMIT}/server/data/en/sentence-collector.txt"
)
CV_SHA256 = "31ac8e200449ebd7aee4a8c6bd16d4dafd076cf11f7c3efe1035f0283712d136"
LIBRITTS_REVISION = "0d1718db351207d5a493135a62d5ed8cc4733830"
LIBRITTS_SHARD = "data/train.clean.100/train.clean.100-00000-of-00018.parquet"
COUNT = 3000


def main():
    out = Path(sys.argv[1])
    cache = out.parent / "sources"
    lines = fetch(CV_URL, cache / "cv-sentence-collector.txt", CV_SHA256).read_text(encoding="utf-8").splitlines()
    sentences = sorted({s.strip() for s in lines if 20 <= len(s.strip()) <= 100})
    random.Random(1).shuffle(sentences)
    common_voice = [
        {"id": f"cv-{i:05d}", "source": "common-voice", "text": f"{a} {b}"}
        for i, (a, b) in enumerate(zip(sentences[0::2], sentences[1::2]))
    ]

    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    path = f"datasets/mythicinfinity/libritts_r@{LIBRITTS_REVISION}/{LIBRITTS_SHARD}"
    with HfFileSystem().open(path, block_size=1 << 20) as stream:
        table = pq.ParquetFile(stream).read(columns=["id", "text_normalized"])
    libritts = [
        {"id": f"ltr-{i}", "source": "libritts-r", "text": t}
        for i, t in zip(table.column("id").to_pylist(), table.column("text_normalized").to_pylist())
        if 30 <= len(t) <= 200
    ]
    random.Random(2).shuffle(libritts)
    rows = [row for pair in zip(common_voice[: COUNT // 2], libritts[: COUNT // 2]) for row in pair]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} texts in {out}")


if __name__ == "__main__":
    main()
