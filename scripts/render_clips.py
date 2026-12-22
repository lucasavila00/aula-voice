"""The audio of a checkpoint on some validation clips of a set, on its own timing, pitch and voicing (CPU).

    .venv/bin/python scripts/render_clips.py <checkpoint> <set folder> <output folder> [--name NAME] [--ids ID ...]

It writes one file for each clip, `<clip id>--<name>.wav`. Render each checkpoint into the same folder with its own
name, then compare them with `python -m aula_voice.play <output folder>`. The default clips are 8 texts of
full-015-george; the last 4 have many /s/, /sh/, /ch/ and /f/.
"""

import argparse
from pathlib import Path

import torch

from aula_voice.config import Config
from aula_voice.dataset import Clips
from aula_voice.model import Student
from aula_voice.train import write_wav

IDS = ("aula-style-00036", "common-voice-00003", "common-voice-00013", "libritts-r-00020",
       "aula-style-03046", "aula-style-04687", "libritts-r-01197", "template-00140")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--name", help="The name of the variant (default: the file name of the checkpoint)")
    p.add_argument("--ids", nargs="+", default=IDS)
    p.add_argument("--pitch-labels", default="exact", help="The kind of labels of the set, as in aula_voice.train")
    args = p.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = Config.from_dict(state["config"])
    model = Student(config).eval()
    model.load_state_dict(state["model"])
    clips = Clips(args.data, "validation", config, preload=False, pitch_labels=args.pitch_labels)
    index = {row["id"]: i for i, row in enumerate(clips.rows)}
    missing = sorted(set(args.ids) - set(index))
    if missing:
        raise SystemExit(f"not in the validation clips: {missing}")
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.ids:
        tokens = clips[index[name]]["tokens"][None]
        wave, _, _ = model.synthesize(tokens, torch.tensor([tokens.shape[1]]), torch.tensor([0]))
        path = args.out / f"{name}--{args.name or args.checkpoint.stem}.wav"
        write_wav(path, wave[0].numpy(), config.sample_rate)
        print(path)


if __name__ == "__main__":
    main()
