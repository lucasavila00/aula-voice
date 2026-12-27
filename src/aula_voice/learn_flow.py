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

`--plan` gives a voice that samples its pitch and its lengths one reading for both (Config.plan). It is two runs from the same
checkpoint, in any order: `--what durations --plan` and `--what prosody --plan`. Each learns from the plans of the recordings,
so neither needs the other. The voice has `duration_flow` of the one and `prosody_flow` of the other.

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

from .config import FLOW, Config
from .dataset import BucketSampler, Clips, collate
from .flow import CURVES, PLANNED, shift, token_means
from .levels import BANDS, high_levels
from .lively import liveliness, scores
from .model import Student, length_mask
from .train import atomic_save

LEFT = 0.05
EMA = 0.999
SYSTEM = "learn_flow"
PLACES = {"prosody": ("prosody_head", "prosody_flow"), "durations": ("duration", "duration_flow")}   # the average, the new network


def widen(model, weights):
    """The weights of a voice for `model`, which has Config.high_levels, Config.lively or Config.plan too: the new weights are 0, so
    the networks give the same lengths, pitch, voicing and energy as before, and the sound part does not hear the levels."""
    own = model.state_dict()
    wide = {}
    for name, value in own.items():
        old = weights.get(name)
        if old is None and ".level_" in name:
            old = value   # they start at 0 (model.ConvNeXtSourceHead)
        elif old is not None and old.shape != value.shape:
            if not name.startswith(("prosody_flow.", "duration_flow.")):
                raise SystemExit(f"the checkpoint does not fit the model: {name}")
            new = torch.ones_like(value) if name.endswith(".scale") else torch.zeros_like(value)
            new[tuple(slice(size) for size in old.shape)] = old
            old = new
        if old is not None:
            wide[name] = old
    if model.config.plan and len(weights["duration_flow.mean"]) == 1:   # the pitch and the energy of a token have the units of the curves
        for name in ("mean", "scale"):
            wide[f"duration_flow.{name}"][1:] = weights[f"prosody_flow.{name}"][PLANNED]
    model.load_state_dict(wide)
    return model


def start(path, what="prosody", **more):
    """The Student of a checkpoint, with a new network in place of its predictor of the average. `more`: the checkpoint has the
    networks that sample, and it learns these settings of Config too."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    old, new = PLACES[what]
    if more:
        model = widen(Student(dataclasses.replace(Config.from_dict(state["config"]), **more)), state["model"])
        return model.eval().requires_grad_(False), getattr(model, new)
    model = Student(dataclasses.replace(Config.from_dict(state["config"]), **{what: FLOW}))
    weights = {name: value for name, value in state["model"].items() if not name.startswith(f"{old}.")}
    missing, extra = model.load_state_dict(weights, strict=False)
    if extra or len(weights) == len(state["model"]) or any(not name.startswith(f"{new}.") for name in missing):
        raise SystemExit(f"{path} is not a voice with the predictor of the average: {missing} {extra}")
    return model.eval().requires_grad_(False), getattr(model, new)


class States:
    """The states of prosody_stack (float16) and the contours of all the clips of a split, on the device. With Config.plan, the
    states have the plan of the recording beside them."""

    names = ("pitch", "voicing", "energy", "levels")

    @torch.no_grad()
    def __init__(self, model, clips, device):
        self.lengths = clips.lengths
        self.starts = [0]
        for length in self.lengths:
            self.starts.append(self.starts[-1] + length)
        self.states = torch.empty(self.starts[-1], model.config.channels, dtype=torch.float16, device=device)
        self.contours = torch.empty(self.starts[-1], 3, device=device)
        self.levels = torch.empty(self.starts[-1], BANDS, dtype=torch.float16, device=device) if model.config.high_levels else None
        self.plan = torch.empty(self.starts[-1], len(PLANNED), device=device) if model.config.plan else None
        lively = {}
        order = sorted(range(len(clips)), key=lambda i: self.lengths[i])
        for first in range(0, len(order), 8):
            rows = order[first:first + 8]
            items = [clips[i] for i in rows]
            if model.config.lively is not None:
                lively |= {i: liveliness(item["tokens"], item["durations"], *item["prosody"][:, :2].T) for i, item in zip(rows, items)}
            batch = collate(items, device)
            hidden, token_mask = model.encode(batch["tokens"], batch["token_lengths"], batch["speakers"])
            frames, mask, _, owner = model.expand(hidden, batch["durations"], token_mask, batch["speakers"])
            states = model.prosody_stack(frames, mask)
            if self.plan is not None:
                plan = model.prosody_flow.on_frames(token_means(batch["prosody"][..., PLANNED], batch["durations"]), owner)
            if self.levels is not None:
                levels = high_levels(batch["wave"], batch["prosody"][..., 1])
            for row, i in enumerate(rows):
                part = slice(self.starts[i], self.starts[i + 1])
                self.states[part] = states[row, :self.lengths[i]].half()
                self.contours[part] = batch["prosody"][row, :self.lengths[i]]
                if self.levels is not None:
                    self.levels[part] = levels[row, :self.lengths[i]].half()
                if self.plan is not None:
                    self.plan[part] = plan[row, :self.lengths[i]]
        self.lively = None
        if lively:
            self.lively, mean, scale = scores([lively[i] for i in range(len(clips))])
            print(f"liveliness: mean {mean:.2f} semitones, standard deviation {scale:.2f}, "
                  f"{sum(value is None for value in lively.values())} of {len(lively)} clips are too short", flush=True)

    def units(self):
        """(mean, scale) of the curves. The pitch counts where it is voiced."""
        pitch = self.contours[self.contours[:, 1] > 0.5, 0]
        energy = self.contours[:, 2]
        return (torch.stack((pitch.mean(), pitch.new_tensor(0.5), energy.mean())),
                torch.stack((pitch.std(), pitch.new_tensor(0.5), energy.std())))

    def batch(self, rows, generator):
        """(states, contours, mask) of the clips `rows`."""
        parts = [slice(self.starts[i], self.starts[i + 1]) for i in rows]
        pad = torch.nn.utils.rnn.pad_sequence
        lengths = torch.tensor([self.lengths[i] for i in rows], device=self.states.device)
        contours = pad([self.contours[p] for p in parts], batch_first=True)
        if self.levels is not None:
            contours = torch.cat((contours, pad([self.levels[p] for p in parts], batch_first=True).float()), dim=-1)
        states = pad([self.states[p] for p in parts], batch_first=True).float()
        if self.plan is not None:
            states = torch.cat((states, pad([self.plan[p] for p in parts], batch_first=True)), dim=-1)
        if self.lively is not None:
            states = torch.cat((states, self.lively[list(rows)].to(states)[:, None, None].expand(-1, states.shape[1], 1)), dim=-1)
        return states, contours, length_mask(lengths)


class Lengths(States):
    """The states of the text encoder and log(1 + frames) of each token, for all the clips of a split. With Config.plan, also the
    mean log F0 and the mean energy of each token."""

    names = ("durations", "pitch", "energy")

    @torch.no_grad()
    def __init__(self, model, clips, device):
        items = []
        for item in map(clips.__getitem__, range(len(clips))):
            contours = item["durations"].float()[:, None]
            if model.config.plan:
                contours = torch.cat((contours, token_means(item["prosody"][None][..., PLANNED], item["durations"][None])[0]), dim=-1)
            items.append({"tokens": item["tokens"], "contours": contours})
        self.levels = self.plan = self.lively = None
        self.lengths = [len(item["tokens"]) for item in items]
        self.starts = [0, *itertools.accumulate(self.lengths)]
        self.states = torch.empty(self.starts[-1], model.config.channels, dtype=torch.float16, device=device)
        self.contours = torch.cat([item["contours"] for item in items]).to(device)
        for i, item in enumerate(items):
            tokens = item["tokens"][None].to(device)
            hidden, _ = model.encode(tokens, torch.tensor([tokens.shape[1]], device=device), torch.zeros(1, dtype=torch.long, device=device))
            self.states[self.starts[i]:self.starts[i + 1]] = hidden[0].half()

    def units(self):
        value = self.contours.log1p()
        return value.mean(0), value.std(0)

    def batch(self, rows, generator):
        states, contours, mask = super().batch(rows, generator)
        frames = contours[..., :1]
        part = torch.rand(frames.shape, generator=generator, device=generator.device).to(frames)
        return states, torch.cat(((frames + part - 0.5).log1p() * mask[..., None], contours[..., 1:]), dim=-1), mask


def flow_loss(flow, states, contours, mask, times, noise):
    """The mean squared error of the speed of the flow, for each curve, over the places of a batch. The levels count as one curve."""
    target = (contours - flow.mean) / flow.scale
    at = times[:, None, None]
    end = flow((at * target + (1 - at) * noise) * mask[..., None], states, times, mask)
    error = ((end.float() - target) / (1 - at).clamp_min(LEFT)).square()
    each = error[mask].mean(0)
    return torch.cat((each[:CURVES], each[CURVES:].mean(0, keepdim=True))) if len(each) > CURVES else each


@torch.no_grad()
def validate(flow, data):
    """The loss on all validation clips, at fixed times and with fixed noise."""
    generator = torch.Generator().manual_seed(0)
    total, frames = 0.0, 0
    rows = sorted(range(len(data.lengths)), key=lambda i: data.lengths[i])
    for repeat in range(4):
        for first in range(0, len(rows), 16):
            states, contours, mask = data.batch(rows[first:first + 16], generator)
            times = shift((torch.arange(len(states)) * 5 % 16 + (repeat + 0.5) / 4) / 16).to(states)
            noise = torch.randn(contours.shape, generator=generator).to(states)
            count = int(mask.sum())
            total = total + flow_loss(flow, states, contours, mask, times, noise) * count
            frames += count
    each = (total / frames).tolist()
    return {"validation_loss": sum(each), **{f"validation_{name}": value for name, value in zip(data.names, each)}}


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--what", choices=tuple(PLACES), default="prosody")
    p.add_argument("--levels", action="store_true",
                   help="The voice samples its pitch already, and learns to sample the levels of the highs with it (Config.high_levels)")
    p.add_argument("--lively", action="store_true",
                   help="The voice samples its pitch already, and learns to read as lively as a number says (Config.lively)")
    p.add_argument("--plan", action="store_true",
                   help="The voice samples its pitch and its lengths already, and learns to decide them together (Config.plan)")
    p.add_argument("--data", type=Path, required=True, help="A data folder made by aula_voice.data")
    p.add_argument("--init-from", type=Path, required=True, help="The checkpoint of the voice")
    p.add_argument("--out", type=Path, required=True, help="The run folder")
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
    more = ({"high_levels": True} if args.levels else {}) | ({"lively": 0.0} if args.lively else {}) | ({"plan": True} if args.plan else {})
    model, average = start(args.init_from, args.what, **more)   # `average` is what validates and what a checkpoint has
    model.to(device)
    clips = {split: Clips(args.data, split, model.config, preload=False, pitch_labels=None) for split in ("train", "validation")}
    data = {split: (States if args.what == "prosody" else Lengths)(model, clips[split], device) for split in clips}
    if not more:   # else the units are those of the network that it had, and 0 and 1 for the levels
        for name, value in zip(("mean", "scale"), data["train"].units()):
            getattr(average, name).copy_(value)
    flow = copy.deepcopy(average).requires_grad_(True).train()
    sampler = BucketSampler(data["train"].lengths, args.batch_frames, args.batch_clips, args.seed)
    generator = torch.Generator(device).manual_seed(args.seed)
    optimizer = torch.optim.AdamW(flow.parameters(), lr=args.learning_rate, betas=(0.9, 0.99), weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / args.warmup)
                                                  * 0.5 * (1 + math.cos(math.pi * min(1.0, step / args.steps))))
    recipe = {name: getattr(args, name) for name in ("steps", "learning_rate", "warmup", "batch_frames", "seed", "what", "batch_clips", "levels", "lively", "plan")}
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
        states, contours, mask = data["train"].batch(sampler.next(), generator)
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
