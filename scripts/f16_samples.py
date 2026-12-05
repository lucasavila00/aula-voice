"""Samples of the fp32 model and the f16 model on the same texts, to hear and see the difference.

    uv run --frozen python scripts/f16_samples.py RELEASE_DIR OUT_DIR [--aula ../aula]

RELEASE_DIR is a release folder (`model.safetensors` and `config.json`). The texts are the probes of the listening
page (`listen/probes.json`) and, with `--aula`, every cue of the chapters of `PATH/projects/*/*.ts` (read by
`chapter_cues.py`). An f16 model is the fp32 model with its weights rounded to float16, which is what aula's
engine runs (aula_voice.f16): `2-f16` has every tensor rounded, `3-f16-text-fp32` keeps the text side in float32.

It writes OUT_DIR in the layout of `aula_voice.play`: `1-fp32/ITEM.wav`, `2-f16/ITEM.wav` and
`3-f16-text-fp32/ITEM.wav` for each text, and a
`README.md` with the numbers (also in `report.json`). Then play it, with the spectrograms side by side (tick the two
files of a row, then the keys A and B switch between them, and the difference spectrogram shows B minus A):

    uv run python -m aula_voice.play OUT_DIR
"""

import argparse
import json
import sys
from pathlib import Path

import soundfile as sf

from aula_voice import aula_text
from aula_voice.f16 import TEXT_SIDE, compare, half_model, speak
from aula_voice.release import load

sys.path.insert(0, str(Path(__file__).parent))
from chapter_cues import cues  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def texts(aula):
    """`(item, text)` for the probes, and for the cues of the projects of the aula checkout `aula`."""
    out = [(f"probe-{p['id']}", p["text"]) for p in json.loads((ROOT / "listen/probes.json").read_text(encoding="utf-8"))]
    if aula is not None:
        for chapter in sorted(Path(aula, "projects").glob("*/*.ts")):
            if chapter.name == "index.ts":
                continue
            for number, cue in enumerate(cues(chapter.read_text(encoding="utf-8")), 1):
                out.append((f"{chapter.parent.name}.{chapter.stem}.{number:02d}", cue))
    return out


def summarize(rows, variant):
    each = [r[variant] for r in rows]
    return {
        "texts": len(rows),
        "texts_with_different_durations": sum(not c["same_durations"] for c in each),
        "texts_with_different_sample_count": sum(not c["same_samples"] for c in each),
        "max_duration_difference_frames": max(c["max_duration_difference_frames"] for c in each),
        "min_snr_db_same_durations": min((c["snr_db"] for c in each if c["same_durations"]), default=None),
        "max_sample_difference_same_durations": max((c["max_sample_difference"] for c in each if c["same_durations"]), default=None),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("release_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--aula", type=Path, help="A checkout of aula: its project cues are samples too")
    args = parser.parse_args()
    full = load(args.release_dir)
    models = {"1-fp32": full, "2-f16": half_model(full), "3-f16-text-fp32": half_model(full, TEXT_SIDE)}
    rate = full.config.sample_rate
    items = texts(args.aula)
    batches = aula_text.token_batches([text for _, text in items])
    for variant in models:
        (args.out_dir / variant).mkdir(parents=True, exist_ok=True)
    rows = []
    for (item, text), runs in zip(items, batches):
        ids = [run["ids"] for run in runs]
        heard = {variant: speak(model, ids) for variant, model in models.items()}
        for variant, (wave, _) in heard.items():
            sf.write(str(args.out_dir / variant / f"{item}.wav"), wave, rate, subtype="PCM_16")
        row = {"item": item, "text": text, "seconds": round(heard["1-fp32"][0].size / rate, 3)}
        for variant in list(models)[1:]:
            row[variant] = compare(heard["1-fp32"], heard[variant])
        rows.append(row)
        print(item, {v: f"{row[v]['snr_db']:.1f} dB" + ("" if row[v]["same_durations"] else " DURATIONS") for v in list(models)[1:]}, flush=True)
    summary = {variant: summarize(rows, variant) for variant in list(models)[1:]}
    (args.out_dir / "report.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1) + "\n", encoding="utf-8")
    lines = [
        "fp32 against f16 (the weights rounded to float16; the model is run in float32). f16 is lossy: its audio is not "
        "byte-identical with the audio of fp32. 1-fp32 is the reference. 2-f16 has every tensor in float16. "
        "3-f16-text-fp32 keeps the token and voice tables, the text encoder and the duration predictor in float32.",
        "",
        "When the durations differ by a frame (12.5 ms), the audio after that point moves in time, so the SNR of the "
        "whole text is low even if it sounds the same: listen, and see the spectrograms.",
        "",
        "variant | texts | texts with a different duration | texts with a different sample count | max duration diff (frames) | min SNR dB (equal durations) | max sample diff (equal durations)",
        "--- | --- | --- | --- | --- | --- | ---",
        *(f"{v} | {t['texts']} | {t['texts_with_different_durations']} | {t['texts_with_different_sample_count']} | {t['max_duration_difference_frames']} | {t['min_snr_db_same_durations']:.1f} | {t['max_sample_difference_same_durations']:.3f}" for v, t in summary.items()),
        "",
        "item | seconds | f16: SNR dB | f16: same durations | f16-text-fp32: SNR dB | f16-text-fp32: same durations",
        "--- | --- | --- | --- | --- | ---",
        *(f"{r['item']} | {r['seconds']} | {r['2-f16']['snr_db']:.1f} | {r['2-f16']['same_durations']} | {r['3-f16-text-fp32']['snr_db']:.1f} | {r['3-f16-text-fp32']['same_durations']}" for r in rows),
    ]
    (args.out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
