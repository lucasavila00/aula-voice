"""Teach a voice that samples its pitch and its lengths (aula_voice.flow) the hyphen between two words (issue #239). A step of the pretraining.

    python -m aula_voice.learn_symbol --data <set folder> --init-from <checkpoint> --out <run folder>

The token `-` starts as a copy of the space, so the voice reads a text as before. Three things train: the row of `-` in the
token table, `prosody_flow` and `duration_flow`. All the other weights stay, so the states of a clip with no hyphen stay too:
they are in the memory of the device, as in learn_flow. Each step has a batch of these clips and `--hyphens` clips with a
hyphen, whose states are computed again from the row of now.

The targets, the loss, the running mean of the weights and best.pt are those of learn_flow. A run resumes from latest.pt in
its folder. `metrics.jsonl` has the validation loss of the clips with a hyphen and of the others.
"""

import argparse
import copy
import json
import math
import time
from pathlib import Path

import torch

from .config import FLOW, Config
from .dataset import BucketSampler, Clips, collate
from .flow import shift
from .learn_flow import EMA, Lengths, States, flow_loss, validate
from .model import Student
from .text import VOCAB
from .pretrain import atomic_save

HYPHEN, SPACE = VOCAB["-"], VOCAB[" "]
SYSTEM = "learn_symbol"
NETWORKS = {"prosody": "prosody_flow", "durations": "duration_flow"}


def start(path):
    """The Student of a checkpoint, with the space's row for the hyphen."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    config = Config.from_dict(state["config"])
    if (config.prosody, config.durations) != (FLOW, FLOW):
        raise SystemExit(f"{path} is not a voice that samples its pitch and its lengths")
    model = Student(config)
    model.load_state_dict(state["model"])
    model.eval().requires_grad_(False)
    model.tokens.weight[HYPHEN] = model.tokens.weight[SPACE]
    return model


def learner(model):
    """A copy of `model` for the training, and its weights that train: {name: weight}. Of the token table only the row of the
    hyphen has a gradient, and with no gradient and no weight decay the other rows do not change."""
    live = copy.deepcopy(model)
    for name in NETWORKS.values():
        getattr(live, name).requires_grad_(True).train()
    live.tokens.weight.requires_grad_(True)
    only = torch.zeros_like(live.tokens.weight)
    only[HYPHEN] = 1
    live.tokens.weight.register_hook(lambda gradient: gradient * only)
    return live, {name: value for name, value in live.named_parameters() if value.requires_grad}


def fresh_states(model, items, device):
    """{network: [the states of each clip]} of the clips `items`, from the weights of `model`."""
    batch = collate(items, device)
    known = None
    if model.config.text_states:   # each item has them (learn_reading)
        known = [item["known"][0][item["known"][1]] if isinstance(item["known"], tuple) else item["known"] for item in items]
        known = torch.nn.utils.rnn.pad_sequence(known, batch_first=True).to(device).float()
    hidden, token_mask = model.encode(batch["tokens"], batch["token_lengths"], batch["speakers"], known)
    frames, mask, _, _ = model.expand(hidden, batch["durations"], token_mask, batch["speakers"])
    stack = model.prosody_stack(frames, mask)
    return {"prosody": [row[:length] for row, length in zip(stack, batch["frame_lengths"].tolist())],
            "durations": [row[:length] for row, length in zip(hidden, batch["token_lengths"].tolist())]}


class Split:
    """The clips of a split: the states of both networks (learn_flow), and the clips that have a hyphen."""

    def __init__(self, model, clips, device):
        self.device = device
        self.data = {"prosody": States(model, clips, device), "durations": Lengths(model, clips, device)}
        items = {i: clips[i] for i in range(len(clips))
                 if HYPHEN in clips.shards[clips.rows[i]["shard"]]["ids"][slice(*clips.rows[i]["tokens"])]}
        # The states need no audio.
        self.items = {i: {**item, "wave": item["wave"][:1]} for i, item in items.items()}
        self.plain = [i for i in range(len(clips)) if i not in self.items]

    def states(self, model, rows):
        """{network: {clip: states}} of clips with a hyphen, from the weights of `model`."""
        return {what: dict(zip(rows, states)) for what, states in fresh_states(model, [self.items[i] for i in rows], self.device).items()}

    @torch.no_grad()
    def refresh(self, model):
        """The states of the clips with a hyphen in the memory, from the weights of `model`."""
        rows = sorted(self.items, key=lambda i: self.data["prosody"].lengths[i])
        for first in range(0, len(rows), 8):
            for what, states in self.states(model, rows[first:first + 8]).items():
                data = self.data[what]
                for i, value in states.items():
                    data.states[data.starts[i]:data.starts[i + 1]] = value.half()

    def validate(self, model):
        self.refresh(model)
        out = {}
        for kind, rows in (("", self.plain), ("hyphen_", list(self.items))):
            for what, name in NETWORKS.items():
                found = validate(getattr(model, name), self.data[what], rows)
                total = found.pop("validation_loss")
                out |= {f"{kind}{key}": value for key, value in ({f"validation_{what}_all": total} | found if len(found) > 1 else found).items()}
        # Both networks and both kinds of clips count, each clip one time.
        share = len(self.items) / (len(self.items) + len(self.plain))
        loss = [out[f"{kind}validation_prosody_all"] + out[f"{kind}validation_durations"] for kind in ("", "hyphen_")]
        return {"validation_loss": loss[0] * (1 - share) + loss[1] * share, **out}


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="A data folder with the hyphen in its phonemes")
    p.add_argument("--init-from", type=Path, required=True, help="The checkpoint of the voice")
    p.add_argument("--out", type=Path, required=True, help="The run folder")
    p.add_argument("--steps", type=int, default=10000, help="The learning rate falls to 0 at the end (a cosine)")
    p.add_argument("--learning-rate", type=float, default=2e-4)
    p.add_argument("--row-learning-rate", type=float, default=2e-3, help="That of the row of the hyphen, whose numbers are about 0.7")
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--hyphens", type=int, default=4, help="Clips with a hyphen in each step")
    p.add_argument("--batch-frames", type=int, default=12800, help="Frames, or tokens for the durations")
    p.add_argument("--batch-clips", type=int, default=64)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--milestone-every", type=int, default=5000)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--device", default="cuda")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    model = start(args.init_from).to(device)   # the running mean: what validates and what a checkpoint has
    splits = {name: Split(model, Clips(args.data, name, model.config, preload=False, pitch_labels=None), device) for name in ("train", "validation")}
    train = splits["train"]
    if not train.items or not splits["validation"].items:
        raise SystemExit(f"{args.data} has no clips with a hyphen")
    live, weights = learner(model)
    table = "tokens.weight"
    groups = [{"params": [weights[table]], "lr": args.row_learning_rate, "weight_decay": 0.0},
              *({"params": [v for k, v in weights.items() if k.startswith(f"{name}.")], "lr": args.learning_rate} for name in NETWORKS.values())]
    optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.99), weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / args.warmup)
                                                  * 0.5 * (1 + math.cos(math.pi * min(1.0, step / args.steps))))
    samplers = {what: BucketSampler([train.data[what].lengths[i] for i in train.plain], args.batch_frames, args.batch_clips, args.seed) for what in NETWORKS}
    hyphens = sorted(train.items)
    generator = torch.Generator(device).manual_seed(args.seed)
    pick = torch.Generator().manual_seed(args.seed)
    recipe = {name: getattr(args, name) for name in ("steps", "learning_rate", "row_learning_rate", "warmup", "hyphens", "batch_frames", "batch_clips", "seed")}
    step, best, latest = 0, math.inf, args.out / "latest.pt"
    means = dict(model.named_parameters())
    if latest.is_file():
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        if saved[SYSTEM] != recipe:
            raise SystemExit(f"{latest} has other settings: {saved[SYSTEM]}")
        model.load_state_dict(saved["model"])
        live.load_state_dict(saved["live"], strict=False)
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        for what, sampler in samplers.items():
            sampler.load_state(saved["samplers"][what])
        generator.set_state(saved["noise"])
        pick.set_state(saved["pick"])
        torch.set_rng_state(saved["random"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["random_cuda"])
        step, best = saved["step"], saved["best"]

    def save(path):
        random = {"random": torch.get_rng_state()}   # of the dropout
        if device.type == "cuda":
            random["random_cuda"] = torch.cuda.get_rng_state()
        atomic_save({"format": 1, "config": model.config.to_dict(), "model": model.state_dict(), "step": step, "best": best, SYSTEM: recipe,
                     "live": {name: value.detach() for name, value in weights.items()}, "optimizer": optimizer.state_dict(),
                     "scheduler": scheduler.state_dict(), "samplers": {what: sampler.state() for what, sampler in samplers.items()},
                     "noise": generator.get_state(), "pick": pick.get_state(), **random}, path)

    def write(record):
        line = json.dumps({"step": step, **record})
        print(line, flush=True)
        with (args.out / "metrics.jsonl").open("a") as stream:
            stream.write(line + "\n")

    if not step:
        write({"event": "start", "hyphen_clips": len(hyphens), "parameters": sum(v.numel() for k, v in weights.items() if k != table) + model.config.channels,
               **splits["validation"].validate(model)})
    total, began = 0.0, time.monotonic()
    while step < args.steps:
        chosen = [hyphens[i] for i in torch.randperm(len(hyphens), generator=pick)[:args.hyphens].tolist()]
        optimizer.zero_grad(set_to_none=True)
        fresh, again = train.states(live, chosen), 0.0
        for what, name in NETWORKS.items():
            # The clips with a hyphen are a batch of their own: a long one in a batch of short ones needs much memory. A frame counts the same in both.
            batches = [train.data[what].batch([train.plain[i] for i in samplers[what].next()], generator), train.data[what].batch(chosen, generator, fresh[what])]
            whole = sum(mask.sum() for *_, mask in batches)
            for (states, contours, mask), hyphen in zip(batches, (False, True)):
                times = shift(torch.rand(len(states), generator=generator, device=device))
                noise = torch.randn(contours.shape, generator=generator, device=device)
                loss = flow_loss(getattr(live, name), states, contours, mask, times, noise).sum() * mask.sum() / whole
                total = total + loss.detach()
                if hyphen:
                    again = again + loss   # both networks read the states of one pass
                else:
                    loss.backward()
        again.backward()
        for group in optimizer.param_groups:
            torch.nn.utils.clip_grad_norm_(group["params"], 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        step += 1
        with torch.no_grad():
            keep = min(EMA, step / (step + 10))
            for name, value in weights.items():
                means[name].lerp_(value, 1 - keep)
        if step % args.eval_every == 0 or step == args.steps:
            count = step % args.eval_every or args.eval_every
            result = splits["validation"].validate(model)
            row, space = model.tokens.weight[HYPHEN], model.tokens.weight[SPACE]
            write({"loss": float(total) / count, "steps_per_second": count / (time.monotonic() - began), "moved": float((row - space).norm() / space.norm()), **result})
            if result["validation_loss"] < best:
                best = result["validation_loss"]
                save(args.out / "best.pt")
            save(latest)
            total, began = 0.0, time.monotonic()
        if step % args.milestone_every == 0 or step == args.steps:
            save(args.out / f"milestone-{step:08d}.pt")


if __name__ == "__main__":
    main()
