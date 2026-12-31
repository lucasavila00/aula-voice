"""The audio of a checkpoint on some validation clips of a set, on its own timing, pitch and voicing (CPU).

    .venv/bin/python scripts/render_clips.py <checkpoint> <set folder> <output folder> [--name NAME] [--ids ID ...]
        [--g2p g2p.safetensors] [--probes]

--g2p: the text of each clip goes through the neural G2P. This is for a voice that reads its phonemes (arm 44).
Without it, the clip gives its own tokens. --probes: the probe texts of the listening page too (listen/probes.json).
A file that is there is not made again.

It writes one file for each clip, `<clip id>--<name>.wav`. Render each checkpoint into the same folder with its own
name, then compare them with `python -m aula_voice.play <output folder>`. The default clips are 8 texts of
full-015-george; the last 4 have many /s/, /sh/, /ch/ and /f/.
"""

import argparse
from pathlib import Path

import torch

from aula_voice.config import Config
from aula_voice.dataset import Clips
from aula_voice.g2p.model import load_model
from aula_voice.g2p.evaluate import read_texts
from aula_voice.listen import LISTEN, load_probe_tokens, load_probes
from aula_voice.model import Student
from aula_voice.text import tokenize
from aula_voice.pretrain import write_wav

IDS = ("aula-style-00036", "common-voice-00003", "common-voice-00013", "libritts-r-00020",
       "aula-style-03046", "aula-style-04687", "libritts-r-01197", "template-00140")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--name", help="The name of the variant (default: the file name of the checkpoint)")
    p.add_argument("--ids", nargs="+", default=IDS)
    p.add_argument("--pitch-labels", default="exact", help="The kind of labels of the set, as in aula_voice.pretrain")
    p.add_argument("--g2p", type=Path, help="The model file of the G2P that the checkpoint reads")
    p.add_argument("--probes", action="store_true", help="Also the probe texts of the listening page")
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
    # For each text, its batches of token ids (without the pads).
    tokens = {name: [clips[index[name]]["tokens"][1:-1].tolist()] for name in args.ids}
    texts = {name: clips.rows[index[name]]["text"] for name in args.ids}
    if args.probes:
        probes = load_probes()
        tokens |= {k: [batch["ids"] for batch in batches] for k, batches in load_probe_tokens(LISTEN, probes).items()}
        texts |= {probe["id"]: probe["text"] for probe in probes}
    if args.g2p:
        found = read_texts(load_model(args.g2p), list(texts.values()), "en")
        tokens = {name: [tokenize(phonemes)] for name, phonemes in zip(texts, found, strict=True)}
        for name, phonemes in zip(texts, found, strict=True):
            print(f"{name}  {phonemes}")
    args.out.mkdir(parents=True, exist_ok=True)
    for name, batches in tokens.items():
        path = args.out / f"{name}--{args.name or args.checkpoint.stem}.wav"
        if path.exists():
            continue
        waves = []
        for ids in batches:
            row = torch.tensor([[0, *ids, 0]])
            waves.append(model.synthesize(row, torch.tensor([row.shape[1]]), torch.tensor([0]))[0][0])
        write_wav(path, torch.cat(waves).numpy(), config.sample_rate)
        print(path)


if __name__ == "__main__":
    main()
