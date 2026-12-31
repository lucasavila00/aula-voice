"""The curves that a voice gives for clips of its training set: the pitch, the voicing, the energy and the levels of the highs, with the lengths of the
teacher. The sound part then trains on them too (`aula_voice.pretrain --own-curves`). A step of the pretraining.

    python -m aula_voice.own_curves --voice <joined voice> --data <set folder> --text-states <folder> --out own-curves.pt

It runs on the CPU, in --jobs processes. The file is {clip id: [frames, curves] in half precision}. Make it again when the network of the pitch changes.
"""

import argparse
import multiprocessing
from pathlib import Path

import torch

from .config import Config
from .dataset import Clips
from .model import Student
from .pretrain import atomic_save

SHORTEST = 160   # frames, 2 s


@torch.inference_mode()
def curves(model, item, known):
    """[frames, 3 and the levels]: what `Student.synthesize` gives to the sound part, with the lengths of the clip."""
    tokens, lengths, voice = item["tokens"][None], item["durations"][None], torch.zeros(1, dtype=torch.long)
    rows, index = known if isinstance(known, tuple) else (known, slice(None))
    hidden, mask = model.encode(tokens, torch.tensor([tokens.shape[1]]), voice, known=rows[index].float()[None])
    frames, frame_mask, _, owner = model.expand(hidden, lengths, mask, voice)
    condition, levels = model.sound_inputs(model.predict_prosody(frames, frame_mask, tokens)[1], tokens, owner, frame_mask)
    return torch.cat((condition, levels), dim=-1)[0].half()


def work(i):
    torch.set_num_threads(1)
    model, clips, known = work.of
    name = clips.rows[i]["id"]
    return name, curves(model, clips[i], known[name]).numpy()   # a tensor would hold a file open until the end


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("voice", "data", "text-states", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--clips", type=int, default=2400)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--seed", type=int, default=5)
    args = p.parse_args(argv)
    state = torch.load(args.voice, map_location="cpu", weights_only=True)
    model = Student(Config.from_dict(state["config"])).eval()
    model.load_state_dict(state["model"])
    clips = Clips(args.data, "train", model.config, preload=False, pitch_labels=None)
    known = torch.load(args.text_states / "train.pt", weights_only=True)
    order = torch.randperm(len(clips), generator=torch.Generator().manual_seed(args.seed)).tolist()
    picked = [i for i in order if clips.rows[i]["id"] in known and clips.lengths[i] >= SHORTEST][:args.clips]
    work.of = model, clips, known
    with multiprocessing.get_context("fork").Pool(args.jobs) as pool:
        out = {name: torch.from_numpy(value) for name, value in pool.imap_unordered(work, picked, chunksize=4)}
    atomic_save(out, args.out)
    print(f"{args.out}: the curves of {len(out)} clips")


if __name__ == "__main__":
    main()
