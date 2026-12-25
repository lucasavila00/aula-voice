"""Train a predictor that samples (aula_voice.flow) for a voice that has the predictor of the average.

    python -m aula_voice.learn_flow [--what durations] --data <set folder> --init-from <checkpoint> --out <run folder>

The network takes the place of `prosody_head`, or of `duration` with `--what durations`. Only it trains. All the other weights
stay those of the checkpoint, so the states that it reads do not change: the script computes them one time, at the start, and
keeps them in the memory of the device (for George, 29 hours: about 3 GB for the prosody, and 0.6 GB for the durations).

The target is what each clip has. For the prosody it is the contour: log F0 (a straight line across an unvoiced part), voicing
(0 or 1) and energy. For the durations it is log(1 + frames) of each token, with a random part of a frame added. A training
point is a mix of noise and target at a random time, and the network gives the target. The loss is that of the speed of the
flow: the squared error, divided by the square of the time that is left (at least LEFT). There is no loss on the audio, no
critic, and no loss on the size of the moves.

The weights that a checkpoint has are the running mean of the trained ones (EMA). best.pt has the lowest validation loss. A run
resumes from latest.pt in its folder.
"""

import argparse
import copy
import dataclasses
import itertools
import json
import math
import time
from pathlib import Path

import torch

from .config import FLOW, READERS, Config
from .dataset import BucketSampler, Clips, collate
from .flow import shift
from .model import Attention, Student, length_mask
from .questions import falling
from .train import atomic_save

LEFT = 0.05
EMA = 0.999
SYSTEM = "learn_flow"
CURVE_NAMES = ("pitch", "voicing", "energy")
PLACES = {"prosody": ("prosody_head", "prosody_flow"), "durations": ("duration", "duration_flow")}   # the average, the new network


def start(path, what="prosody", reader=READERS[0], fresh=False):
    """(the Student of a checkpoint, its network that samples `what`, True when the checkpoint has that network). It is a new
    network in place of the predictor of the average, or the one of the checkpoint. The own copy of its reader starts as the
    voice's layers, or from random weights with `fresh`."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    old, new = PLACES[what]
    model = Student(dataclasses.replace(Config.from_dict(state["config"]), **{what: FLOW}, **({"prosody_reader": reader} if what == "prosody" else {})))
    weights = {name: value for name, value in state["model"].items() if not name.startswith(f"{old}.")}
    missing, extra = model.load_state_dict(weights, strict=False)
    if extra or any(not name.startswith(f"{new}.") for name in missing):
        raise SystemExit(f"{path} is not a voice: {missing} {extra}")
    for name, layers in (("stack", model.prosody_stack), ("encoder", model.encoder)):
        if f"{new}.{name}.norm.weight" in missing and not fresh:
            getattr(getattr(model, new), name).load_state_dict(layers.state_dict())
    return model.eval().requires_grad_(False), getattr(model, new), f"{new}.mean" not in missing


class States:
    """The states of prosody_stack (float16) and the contours of all the clips of a split, on the device."""

    @torch.no_grad()
    def __init__(self, model, clips, device):
        self.lengths = clips.lengths
        self.starts = [0]
        for length in self.lengths:
            self.starts.append(self.starts[-1] + length)
        self.states = torch.empty(self.starts[-1], model.config.channels, dtype=torch.float16, device=device)
        self.contours = torch.empty(self.starts[-1], 3, device=device)
        order = sorted(range(len(clips)), key=lambda i: self.lengths[i])
        for first in range(0, len(order), 8):
            rows = order[first:first + 8]
            batch = collate([clips[i] for i in rows], device)
            hidden, token_mask = model.encode(batch["tokens"], batch["token_lengths"], batch["speakers"])
            frames, mask, _, _ = model.expand(hidden, batch["durations"], token_mask, batch["speakers"])
            states = model.prosody_stack(frames, mask)
            for row, i in enumerate(rows):
                part = slice(self.starts[i], self.starts[i + 1])
                self.states[part] = states[row, :self.lengths[i]].half()
                self.contours[part] = batch["prosody"][row, :self.lengths[i]]

    def units(self):
        """(mean, scale) of the curves. The pitch counts where it is voiced."""
        pitch = self.contours[self.contours[:, 1] > 0.5, 0]
        energy = self.contours[:, 2]
        return (torch.stack((pitch.mean(), pitch.new_tensor(0.5), energy.mean())),
                torch.stack((pitch.std(), pitch.new_tensor(0.5), energy.std())))

    def batch(self, flow, rows, generator):
        """(what `flow` reads, the contours, the mask) of the clips `rows`."""
        parts = [slice(self.starts[i], self.starts[i + 1]) for i in rows]
        pad = torch.nn.utils.rnn.pad_sequence
        lengths = torch.tensor([self.lengths[i] for i in rows], device=self.states.device)
        return (pad([self.states[p] for p in parts], batch_first=True).float(),
                pad([self.contours[p] for p in parts], batch_first=True), length_mask(lengths))


class Texts(States):
    """The tokens, the durations and the contours of all the clips of a split, for a network with its own reader."""

    def __init__(self, model, clips, device):
        self.model, self.lengths = model, clips.lengths
        self.rows = [[item[name].to(device) for name in ("tokens", "durations", "prosody")] for item in map(clips.__getitem__, range(len(clips)))]
        self.contours = torch.cat([row[2] for row in self.rows])

    def batch(self, flow, rows, generator):
        tokens, durations, contours = (torch.nn.utils.rnn.pad_sequence(part, batch_first=True) for part in zip(*(self.rows[i] for i in rows)))
        speakers = torch.zeros(len(rows), dtype=torch.long, device=tokens.device)
        with torch.no_grad():
            hidden, token_mask = self.model.encode(tokens, (durations > 0).sum(1), speakers)
            frames, mask, _, _ = self.model.expand(hidden, durations, token_mask, speakers)
        return flow.read(self.model, frames, mask, tokens, durations, speakers), contours, mask


class Lengths(States):
    """The states of the text encoder and log(1 + frames) of each token, for all the clips of a split."""

    @torch.no_grad()
    def __init__(self, model, clips, device):
        items = [{name: item[name] for name in ("tokens", "durations")} for item in map(clips.__getitem__, range(len(clips)))]
        self.lengths = [len(item["tokens"]) for item in items]
        self.starts = [0, *itertools.accumulate(self.lengths)]
        self.states = torch.empty(self.starts[-1], model.config.channels, dtype=torch.float16, device=device)
        self.contours = torch.cat([item["durations"] for item in items]).to(device).float()[:, None]
        for i, item in enumerate(items):
            tokens = item["tokens"][None].to(device)
            hidden, _ = model.encode(tokens, torch.tensor([tokens.shape[1]], device=device), torch.zeros(1, dtype=torch.long, device=device))
            self.states[self.starts[i]:self.starts[i + 1]] = hidden[0].half()

    def units(self):
        value = self.contours.log1p()
        return value.mean(0), value.std(0)

    def batch(self, flow, rows, generator):
        states, frames, mask = super().batch(flow, rows, generator)
        part = torch.rand(frames.shape, generator=generator, device=generator.device).to(frames)
        return states, (frames + part - 0.5).log1p() * mask[..., None], mask


def flow_loss(flow, states, contours, mask, times, noise):
    """The mean squared error of the speed of the flow, for each curve, over the places of a batch."""
    target = (contours - flow.mean) / flow.scale
    at = times[:, None, None]
    end = flow((at * target + (1 - at) * noise) * mask[..., None], states, times, mask)
    error = ((end.float() - target) / (1 - at).clamp_min(LEFT)).square()
    return error[mask].mean(0)


@torch.no_grad()
def validate(flow, data):
    """The loss on all validation clips, at fixed times and with fixed noise."""
    generator = torch.Generator().manual_seed(0)
    total, frames = 0.0, 0
    rows = sorted(range(len(data.lengths)), key=lambda i: data.lengths[i])
    for repeat in range(4):
        for first in range(0, len(rows), 16):
            states, contours, mask = data.batch(flow, rows[first:first + 16], generator)
            times = shift((torch.arange(len(states)) * 5 % 16 + (repeat + 0.5) / 4) / 16).to(states)
            noise = torch.randn(contours.shape, generator=generator).to(states)
            count = int(mask.sum())
            total = total + flow_loss(flow, states, contours, mask, times, noise) * count
            frames += count
    each = (total / frames).tolist()
    names = CURVE_NAMES if len(each) == len(CURVE_NAMES) else ("durations",)
    return {"validation_loss": sum(each), **{f"validation_{name}": value for name, value in zip(names, each)}}


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--what", choices=tuple(PLACES), default="prosody")
    p.add_argument("--data", type=Path, required=True, help="A data folder made by aula_voice.data")
    p.add_argument("--init-from", type=Path, required=True, help="The checkpoint of the voice. A network that samples trains on")
    p.add_argument("--out", type=Path, required=True, help="The run folder")
    p.add_argument("--without-falling-questions", action="store_true",
                   help="Leave out the training clips where a question falls that must not (aula_voice.questions)")
    p.add_argument("--reader", choices=READERS, default=READERS[0], help="What the network reads (Config.prosody_reader)")
    p.add_argument("--fresh-reader", action="store_true", help="The own copy starts from random weights")
    p.add_argument("--reader-rate", type=float, default=0.2, help="The learning rate of the own copy, as a share")
    p.add_argument("--reader-dropout", type=float, default=0.2)
    p.add_argument("--steps", type=int, default=60000, help="The learning rate falls to 0 at the end (a cosine)")
    p.add_argument("--learning-rate", type=float, default=5e-4)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--batch-frames", type=int, default=12800, help="Frames, or tokens for the durations")
    p.add_argument("--batch-clips", type=int, default=64)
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
    model, average, trained = start(args.init_from, args.what, args.reader, args.fresh_reader)   # `average` is what validates and what a checkpoint has
    model.to(device)
    clips = {split: Clips(args.data, split, model.config, preload=False, pitch_labels=None) for split in ("train", "validation")}
    if args.without_falling_questions:
        rows, count = falling(clips["train"])
        print(json.dumps({"left_out": len(rows), "of": len(clips["train"]), "questions_and_falls": count}), flush=True)
        clips["train"].leave_out(rows)
    kind = Lengths if args.what == "durations" else States if args.reader == READERS[0] else Texts
    data = {split: kind(model, clips[split], device) for split in clips}
    if not trained:
        for name, value in zip(("mean", "scale"), data["train"].units()):
            getattr(average, name).copy_(value)
    flow = copy.deepcopy(average).requires_grad_(True).train()
    sampler = BucketSampler(data["train"].lengths, args.batch_frames, args.batch_clips, args.seed)
    generator = torch.Generator(device).manual_seed(args.seed)
    own = [part for name, part in flow.named_children() if name in ("stack", "encoder")]
    for module in (m for part in own for m in part.modules()):
        if isinstance(module, torch.nn.Dropout):
            module.p = args.reader_dropout
        elif isinstance(module, Attention):
            module.dropout = args.reader_dropout
    copied = [p for part in own for p in part.parameters()]
    others = [p for p in flow.parameters() if all(p is not q for q in copied)]
    optimizer = torch.optim.AdamW([{"params": others}, {"params": copied, "lr": args.learning_rate * args.reader_rate}], lr=args.learning_rate, betas=(0.9, 0.99), weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / args.warmup)
                                                  * 0.5 * (1 + math.cos(math.pi * min(1.0, step / args.steps))))
    recipe = {name: getattr(args, name) for name in ("steps", "learning_rate", "warmup", "batch_frames", "seed", "what", "batch_clips",
                                                      "without_falling_questions", "reader", "fresh_reader", "reader_rate", "reader_dropout")}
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
        write({"event": "start", "parameters": sum(p.numel() for p in flow.parameters()), **validate(average, data["validation"])})
    total, began = 0.0, time.monotonic()
    while step < args.steps:
        states, contours, mask = data["train"].batch(flow, sampler.next(), generator)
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
            result = validate(average, data["validation"])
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
