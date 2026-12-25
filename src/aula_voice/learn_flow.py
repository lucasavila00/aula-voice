"""Train the predictor that samples (aula_voice.flow) for a voice that has the predictor of the average.

    python -m aula_voice.learn_flow --data <set folder> --init-from <checkpoint> --out <run folder>

The network takes the place of `prosody_head`. Only it trains. All the other weights stay those of the checkpoint, so the
states of `prosody_stack` do not change: the script computes them one time, at the start, and keeps them in the memory of
the device (about 3 GB for 29 hours).

The target is the recorded contour of each clip: log F0 (a straight line across an unvoiced part), voicing (0 or 1) and
energy. A training point is a mix of noise and contour at a random time, and the network gives the contour. The loss is that
of the speed of the flow: the squared error, divided by the square of the time that is left (at least LEFT). There is no loss
on the audio, no critic, and no loss on the size of the moves.

The weights that a checkpoint has are the running mean of the trained ones (EMA). A run resumes from latest.pt in its folder.
"""

import argparse
import copy
import dataclasses
import json
import math
import time
from pathlib import Path

import torch

from .config import FLOW, READERS, Config
from .dataset import BucketSampler, Clips
from .flow import shift
from .model import Attention, Student
from .questions import falling
from .train import atomic_save

LEFT = 0.05
EMA = 0.999
SYSTEM = "learn_flow"


def start(path, reader="voice", fresh=False):
    """(the Student of a checkpoint, with a new ProsodyFlow in place of `prosody_head`; True when the checkpoint had one)."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    config = dataclasses.replace(Config.from_dict(state["config"]), prosody=FLOW, prosody_reader=reader)
    model = Student(config)
    weights = {name: value for name, value in state["model"].items() if not name.startswith("prosody_head.")}
    missing, extra = model.load_state_dict(weights, strict=False)
    if extra or any(not name.startswith("prosody_flow.") for name in missing):
        raise SystemExit(f"{path} is not a voice: {missing} {extra}")
    trained = "prosody_flow.mean" not in missing
    for name, original in (("stack", model.prosody_stack), ("encoder", model.encoder)):   # the network's own copy (Config.prosody_reader)
        if f"prosody_flow.{name}.norm.weight" in missing and not fresh:
            getattr(model.prosody_flow, name).load_state_dict(original.state_dict())
    return model.eval().requires_grad_(False), trained


class Data:
    """The tokens, the durations and the contours of all the clips of a split, on the device."""

    def __init__(self, clips, device):
        self.lengths = clips.lengths
        items = [clips[i] for i in range(len(clips))]
        self.rows = [[item[name].to(device) for name in ("tokens", "durations", "prosody")] for item in items]

    def units(self):
        """(mean, scale) of the curves. The pitch counts where it is voiced."""
        contours = torch.cat([row[2] for row in self.rows])
        pitch, energy = contours[contours[:, 1] > 0.5, 0], contours[:, 2]
        return (torch.stack((pitch.mean(), pitch.new_tensor(0.5), energy.mean())),
                torch.stack((pitch.std(), pitch.new_tensor(0.5), energy.std())))

    def batch(self, model, flow, rows):
        """(what `flow` reads, the contours, the mask) of the clips `rows`. Only the parts of `flow` get a gradient."""
        tokens, durations, contours = (torch.nn.utils.rnn.pad_sequence(part, batch_first=True)
                                       for part in zip(*(self.rows[i] for i in rows)))
        speakers = torch.zeros(len(rows), dtype=torch.long, device=tokens.device)
        with torch.no_grad():
            hidden, token_mask = model.encode(tokens, (durations > 0).sum(1), speakers)
            frames, mask, _, _ = model.expand(hidden, durations, token_mask, speakers)
        return flow.read(model, frames, mask, tokens, durations, speakers), contours, mask


def flow_loss(flow, states, contours, mask, times, noise):
    """The mean squared error of the speed of the flow, for each curve [3], over the frames of a batch."""
    target = (contours - flow.mean) / flow.scale
    at = times[:, None, None]
    end = flow((at * target + (1 - at) * noise) * mask[..., None], states, times, mask)
    error = ((end.float() - target) / (1 - at).clamp_min(LEFT)).square()
    return error[mask].mean(0)


@torch.no_grad()
def validate(model, flow, data):
    """The loss on all validation clips, at fixed times and with fixed noise."""
    generator = torch.Generator().manual_seed(0)
    total, frames = 0.0, 0
    rows = sorted(range(len(data.lengths)), key=lambda i: data.lengths[i])
    for repeat in range(4):
        for first in range(0, len(rows), 16):
            states, contours, mask = data.batch(model, flow, rows[first:first + 16])
            times = shift((torch.arange(len(states)) * 5 % 16 + (repeat + 0.5) / 4) / 16).to(states)
            noise = torch.randn(contours.shape, generator=generator).to(states)
            count = int(mask.sum())
            total = total + flow_loss(flow, states, contours, mask, times, noise) * count
            frames += count
    pitch, voicing, energy = (total / frames).tolist()
    return {"validation_loss": pitch + voicing + energy, "validation_pitch": pitch, "validation_voicing": voicing,
            "validation_energy": energy}


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="A data folder made by aula_voice.data")
    p.add_argument("--init-from", type=Path, required=True, help="The checkpoint of the voice. A voice that samples trains on")
    p.add_argument("--out", type=Path, required=True, help="The run folder")
    p.add_argument("--without-falling-questions", action="store_true",
                   help="Leave out the training clips where a question falls that must not (aula_voice.questions)")
    p.add_argument("--reader", choices=READERS, default=READERS[0], help="What the network reads (Config.prosody_reader)")
    p.add_argument("--fresh-reader", action="store_true", help="The own copy starts from random weights")
    p.add_argument("--reader-rate", type=float, default=0.2, help="The learning rate of the own copy, as a share")
    p.add_argument("--reader-dropout", type=float, default=0.1)
    p.add_argument("--steps", type=int, default=60000, help="The learning rate falls to 0 at the end (a cosine)")
    p.add_argument("--learning-rate", type=float, default=5e-4)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--batch-frames", type=int, default=12800)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--milestone-every", type=int, default=10000)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--device", default="cuda")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    model, trained = start(args.init_from, args.reader, args.fresh_reader)
    model.to(device)
    clips = {split: Clips(args.data, split, model.config, preload=False, pitch_labels=None) for split in ("train", "validation")}
    if args.without_falling_questions:
        rows, count = falling(clips["train"])
        print(json.dumps({"left_out": len(rows), "of": len(clips["train"]), "questions_and_falls": count}), flush=True)
        clips["train"].leave_out(rows)
    data = {split: Data(clips[split], device) for split in clips}
    average = model.prosody_flow   # what validates and what a checkpoint has
    if not trained:
        for name, value in zip(("mean", "scale"), data["train"].units()):
            getattr(average, name).copy_(value)
    flow = copy.deepcopy(average).requires_grad_(True).train()
    sampler = BucketSampler(data["train"].lengths, args.batch_frames, 64, args.seed)
    generator = torch.Generator(device).manual_seed(args.seed)
    own = [part for name, part in flow.named_children() if name in ("stack", "encoder")]
    for module in (m for part in own for m in part.modules()):
        if isinstance(module, torch.nn.Dropout):
            module.p = args.reader_dropout
        elif isinstance(module, Attention):
            module.dropout = args.reader_dropout
    copied = {id(p) for part in own for p in part.parameters()}
    optimizer = torch.optim.AdamW([{"params": [p for p in flow.parameters() if id(p) not in copied], "lr": args.learning_rate},
                                   {"params": [p for p in flow.parameters() if id(p) in copied], "lr": args.learning_rate * args.reader_rate}],
                                  betas=(0.9, 0.99), weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / args.warmup)
                                                  * 0.5 * (1 + math.cos(math.pi * min(1.0, step / args.steps))))
    recipe = {name: getattr(args, name) for name in ("steps", "learning_rate", "warmup", "batch_frames", "seed", "without_falling_questions", "reader", "fresh_reader", "reader_rate", "reader_dropout")}
    step, best, latest = 0, math.inf, args.out / "latest.pt"
    if latest.is_file():
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        if saved[SYSTEM] != recipe:
            raise SystemExit(f"{latest} has other settings: {saved[SYSTEM]}")
        model.load_state_dict(saved["model"])
        flow.load_state_dict(saved["flow"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        sampler.load_state(saved["sampler"])
        generator.set_state(saved["noise"])
        torch.set_rng_state(saved["random"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["random_cuda"])
        step, best = saved["step"], saved["best"]

    def save(path):
        random = {"random": torch.get_rng_state()}   # of the dropout
        if device.type == "cuda":
            random["random_cuda"] = torch.cuda.get_rng_state()
        atomic_save({"format": 1, "config": model.config.to_dict(), "model": model.state_dict(), "step": step, "best": best, SYSTEM: recipe,
                     "flow": flow.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                     "sampler": sampler.state(), "noise": generator.get_state(), **random}, path)

    def write(record):
        line = json.dumps({"step": step, **record})
        print(line, flush=True)
        with (args.out / "metrics.jsonl").open("a") as stream:
            stream.write(line + "\n")

    if not step:
        write({"event": "start", "parameters": sum(p.numel() for p in flow.parameters()), **validate(model, average, data["validation"])})
    total, began = 0.0, time.monotonic()
    while step < args.steps:
        states, contours, mask = data["train"].batch(model, flow, sampler.next())
        times = shift(torch.rand(len(states), generator=generator, device=device))
        noise = torch.randn(contours.shape, generator=generator, device=device)
        loss = flow_loss(flow, states, contours, mask, times, noise)
        optimizer.zero_grad(set_to_none=True)
        loss.sum().backward()
        torch.nn.utils.clip_grad_norm_(flow.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        step += 1
        with torch.no_grad():
            keep = min(EMA, step / (step + 10))
            for mean, value in zip(average.parameters(), flow.parameters()):
                mean.lerp_(value, 1 - keep)
        total = total + loss.detach()
        if step % args.eval_every == 0 or step == args.steps:
            count = step % args.eval_every or args.eval_every
            result = validate(model, average, data["validation"])
            write({"loss": float(total.sum()) / count, "steps_per_second": count / (time.monotonic() - began), **result})
            if result["validation_loss"] < best:
                best = result["validation_loss"]
                save(args.out / "best.pt")
            total, began = 0.0, time.monotonic()
        if step % args.save_every == 0 or step == args.steps:
            save(latest)
        if step % args.milestone_every == 0 or step == args.steps:
            save(args.out / f"milestone-{step:08d}.pt")


if __name__ == "__main__":
    main()
