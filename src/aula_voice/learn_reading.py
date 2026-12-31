"""Teach a voice that samples its pitch and its lengths (aula_voice.flow) to read the text for them (Config.reading_encoder). A step of the pretraining.

    python -m aula_voice.learn_reading --data <set folder> --init-from <checkpoint> --out <run folder>

The two networks get their own copy of the text part: `reading_tokens`, `reading_encoder` and `reading_stack` start as
`tokens`, `encoder` and `prosody_stack`. The copy and both networks train together, with the loss of the lengths and the loss
of the pitch on the same clips. All the other weights stay, so the sound part hears the states that it knows.

With `--text-states`, the text part also gets what the G2P knows of each token (aula_voice.g2p.states, Config.text_states),
through one linear layer that starts at 0. With the folder of aula_voice.meaning, these are the states of an English text model
for the words. The run can start from a voice that has the copy already, and these states: it goes on from it.

`--only-pitch` trains only the network of the pitch: for a voice of aula_voice.to_48k, which samples more levels of the highs. The text
part and the lengths stay as they are.

The training needs only the reading side. So what trains is the voice with one text part, and `join` puts its text part and its
networks into the new voice. The targets, the loss and the running mean of the weights are those of learn_flow. The set is small
for a text part: `--dropout` holds it back, and best.pt has the lowest validation loss. `metrics.jsonl` also has the loss of the
running mean on training clips, with no dropout and as many as the validation clips (`train_...`). A run resumes from latest.pt
in its folder.
"""

import argparse
import dataclasses
import json
import math
import time
from pathlib import Path

import torch

from .config import FLOW, Config
from .dataset import BucketSampler, Clips
from .flow import shift
from .learn_flow import EMA, Lengths, States, flow_loss, validate
from .learn_symbol import NETWORKS, fresh_states
from .model import Student
from .pretrain import atomic_save

SYSTEM = "learn_reading"
COPIES = {"tokens": "reading_tokens", "encoder": "reading_encoder", "prosody_stack": "reading_stack"}
ALONE = (*NETWORKS.values(), "text_states")
DRAWS = 4   # noises and times of the lengths for each clip of a step: a clip has far fewer tokens than frames


def start(path, text_states=0, fresh=False):
    """(the Student of a checkpoint with the text part of the reading as its only one, and the weights of the checkpoint). `fresh`:
    what trains has random weights."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    config = Config.from_dict(state["config"])
    if (config.prosody, config.durations) != (FLOW, FLOW) or config.text_states not in (0, text_states):
        raise SystemExit(f"{path} is not a voice that samples its pitch and its lengths, or it knows other --text-states")
    weights = dict(state["model"])
    if config.reading_encoder:
        for name in [name for name in weights if name.partition(".")[0] in COPIES.values()]:
            part, _, rest = name.partition(".")
            weights[f"{next(old for old, new in COPIES.items() if new == part)}.{rest}"] = weights.pop(name)
    model = Student(dataclasses.replace(config, reading_encoder=False, text_states=text_states))
    if fresh:   # the units of the networks stay
        weights |= {name: value.clone() for name, value in model.named_parameters() if name.partition(".")[0] in (*COPIES, *ALONE)}
    if text_states and not config.text_states:
        weights["text_states.weight"] = model.text_states.weight.clone()
    model.load_state_dict(weights)
    return model.eval().requires_grad_(False), state["model"]


def join(voice, reader):
    """The weights of the voice with Config.reading_encoder: those of `voice`, with the text part and the networks of `reader`."""
    out = dict(voice)
    for name, value in reader.items():
        part, _, rest = name.partition(".")
        if part in COPIES:
            out[f"{COPIES[part]}.{rest}"] = value
        elif part in ALONE:
            out[name] = value
    return out


def learner(model, dropout, parts=(*COPIES, *ALONE)):
    """A copy of `model` for the training, and its weights that train, those of `parts`: {name: weight}."""
    live = Student(dataclasses.replace(model.config, dropout=dropout)).to(next(model.parameters()).device).requires_grad_(False)
    live.load_state_dict(model.state_dict())
    for name, part in live.named_children():
        if name in parts:
            part.requires_grad_(True).train()
    return live, {name: value for name, value in live.named_parameters() if value.requires_grad}


class Split:
    """The clips of a split, with no states: each batch gets those of the weights of now."""

    def __init__(self, model, clips, device, known=None):
        """`known`: {clip id: (states [N, Config.text_states], the row of each token in them)}, as aula_voice.meaning writes them, or
        {clip id: states [tokens, Config.text_states]}, as aula_voice.g2p.states does."""
        self.device = device
        self.data = {"prosody": States(model, clips, device, keep=False), "durations": Lengths(model, clips, device, keep=False)}
        # The states need no audio. The clone frees it.
        self.items = [{**item, "wave": item["wave"][:1].clone()} for item in map(clips.__getitem__, range(len(clips)))]
        if known:
            for row, item in zip(clips.rows, self.items):
                item["known"] = known[row["id"]]
                if len(item["known"][1] if isinstance(item["known"], tuple) else item["known"]) != len(item["tokens"]):
                    raise SystemExit(f"{row['id']}: the states of --text-states are those of another text")

    def batches(self, model, rows, generator, draws=1):
        """{network: (states, targets, mask)} of the clips `rows`. The lengths have `draws` rows for each clip."""
        fresh = {what: dict(zip(rows, states)) for what, states in fresh_states(model, [self.items[i] for i in rows], self.device).items()}
        return {what: self.data[what].batch(rows * (draws if what == "durations" else 1), generator, fresh[what]) for what in NETWORKS}

    def validate(self, model, among=None):
        """The losses of `model` with the noise and the times of learn_flow.validate, so they compare with those of its runs."""
        out = {}
        for what, name in NETWORKS.items():
            found = validate(getattr(model, name), Side(self, model, what), among)
            total = found.pop("validation_loss")
            out |= {"validation_prosody_all": total, **found} if what == "prosody" else found
        return {"validation_loss": out["validation_prosody_all"] + out["validation_durations"], **out}


class Side:
    """The clips of a Split for one network, as learn_flow.validate reads them."""

    def __init__(self, split, model, what):
        self.split, self.model, self.data, self.what = split, model, split.data[what], what
        self.lengths = self.data.lengths

    def batch(self, rows, generator):
        states = fresh_states(self.model, [self.split.items[i] for i in rows], self.split.device)[self.what]
        return self.data.batch(rows, generator, dict(zip(rows, states)))


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="A data folder made by aula_voice.data")
    p.add_argument("--validation-data", type=Path, help="The folder that gives the validation clips. A larger set is then measured on the clips of the first one. Default: that of --data")
    p.add_argument("--init-from", type=Path, required=True, help="The checkpoint of the voice")
    p.add_argument("--out", type=Path, required=True, help="The run folder")
    p.add_argument("--steps", type=int, default=20000, help="The learning rate falls to 0 at the end (a cosine)")
    p.add_argument("--learning-rate", type=float, default=2e-4, help="That of the two networks")
    p.add_argument("--text-learning-rate", type=float, default=5e-5, help="That of the text part. 0: it stays as it is")
    p.add_argument("--text-states", type=Path, help="The folder of aula_voice.g2p.states or of aula_voice.meaning")
    p.add_argument("--states-learning-rate", type=float, default=1e-3, help="That of the layer of these states, which starts at 0")
    p.add_argument("--share", type=float, default=1.0, help="Train on this part of the clips. A smaller part is inside a larger one")
    p.add_argument("--fresh", action="store_true", help="What trains starts from random weights, not from those of the voice, which learned all the clips")
    p.add_argument("--only-pitch", action="store_true", help="Only the network of the pitch and of the levels of the highs trains")
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--batch-frames", type=int, default=12800)
    p.add_argument("--batch-clips", type=int, default=64)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--device", default="cuda")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    names = ("train", "validation")
    known = {name: torch.load(args.text_states / f"{name}.pt", weights_only=True) if args.text_states else {} for name in names}
    one = next(iter(known["train"].values()), None)
    width = 0 if one is None else (one[0] if isinstance(one, tuple) else one).shape[1]
    model, voice = start(args.init_from, width, args.fresh)   # `model`: the running mean, which validates and which a checkpoint has
    model.to(device)
    config = dataclasses.replace(model.config, reading_encoder=True)
    folders = {"train": args.data, "validation": args.validation_data or args.data}
    splits = {name: Split(model, Clips(folders[name], name, config, preload=False, pitch_labels=None), device, known[name]) for name in names}
    train, held = splits["train"], splits["validation"]
    used = torch.randperm(len(train.items), generator=torch.Generator().manual_seed(0))[:round(len(train.items) * args.share)].tolist()
    seen = used[:len(held.items)]
    live, weights = learner(model, args.dropout, (NETWORKS["prosody"],)) if args.only_pitch else learner(model, args.dropout)
    means = dict(model.named_parameters())
    groups = [{"params": [v for k, v in weights.items() if k.partition(".")[0] in names], "lr": rate}
              for names, rate in ((COPIES, args.text_learning_rate), (NETWORKS.values(), args.learning_rate), (("text_states",), args.states_learning_rate))]
    groups = [group for group in groups if group["params"]]
    optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.99), weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / args.warmup)
                                                  * 0.5 * (1 + math.cos(math.pi * min(1.0, step / args.steps))))
    sampler = BucketSampler([train.data["prosody"].lengths[i] for i in used], args.batch_frames, args.batch_clips, args.seed)
    generator = torch.Generator(device).manual_seed(args.seed)
    recipe = {name: getattr(args, name) for name in ("steps", "learning_rate", "text_learning_rate", "dropout", "warmup", "batch_frames", "batch_clips", "seed")}
    recipe |= {name: getattr(args, name) for name in ("share", "fresh", "only_pitch") if getattr(args, name) != parser().get_default(name)}
    if args.text_states:
        recipe["states_learning_rate"] = args.states_learning_rate
    step, best, latest = 0, math.inf, args.out / "latest.pt"
    if latest.is_file():
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        if saved[SYSTEM] != recipe:
            raise SystemExit(f"{latest} has other settings: {saved[SYSTEM]}")
        model.load_state_dict(saved["reader"], strict=False)
        live.load_state_dict(saved["live"], strict=False)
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
        reader = {name: means[name].detach() for name in weights}
        atomic_save({"format": 1, "config": config.to_dict(), "model": join(voice, model.state_dict()), "step": step, "best": best, SYSTEM: recipe,
                     "reader": reader, "live": {name: value.detach() for name, value in weights.items()}, "optimizer": optimizer.state_dict(),
                     "scheduler": scheduler.state_dict(), "sampler": sampler.state(), "noise": generator.get_state(), **random}, path)

    def measure():
        fit = train.validate(model, seen)
        return held.validate(model) | {name.replace("validation", "train", 1): value for name, value in fit.items()}

    def write(record):
        line = json.dumps({"step": step, **record})
        print(line, flush=True)
        with (args.out / "metrics.jsonl").open("a") as stream:
            stream.write(line + "\n")

    if not step:
        write({"event": "start", "parameters": [sum(p.numel() for p in group["params"]) for group in groups], **measure()})
    total, began = 0.0, time.monotonic()
    while step < args.steps:
        loss = 0.0
        for what, (states, target, mask) in train.batches(live, [used[i] for i in sampler.next()], generator, DRAWS).items():
            if args.only_pitch and what != "prosody":
                continue
            times = shift(torch.rand(len(states), generator=generator, device=device))
            noise = torch.randn(target.shape, generator=generator, device=device)
            loss = loss + flow_loss(getattr(live, NETWORKS[what]), states, target, mask, times, noise).sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        for group in optimizer.param_groups:
            torch.nn.utils.clip_grad_norm_(group["params"], 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        step += 1
        with torch.no_grad():
            keep = min(EMA, step / (step + 10))
            for name, value in weights.items():
                means[name].lerp_(value, 1 - keep)
        total = total + loss.detach()
        if step % args.eval_every == 0 or step == args.steps:
            count = step % args.eval_every or args.eval_every
            result = measure()
            write({"loss": float(total) / count, "steps_per_second": count / (time.monotonic() - began), **result})
            if result["validation_loss"] < best:
                best = result["validation_loss"]
                save(args.out / "best.pt")
            save(latest)
            total, began = 0.0, time.monotonic()


if __name__ == "__main__":
    main()
