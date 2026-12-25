"""Teach the head what the rule Config.envelope_movement does, so that the voice needs no rule after it.

    python -m aula_voice.learn_rule --data <set folder> --init-from <checkpoint> --rule 3.5 --out <run folder>

The target is the voice itself with the rule: a frozen copy of the head, and aula_voice.movement on its output. The student
is the same head with no rule. Both get the same input. The rule is a fixed function of the head's own output, so each frame
has one right answer, and a frame-by-frame loss does not teach an average (as it does against the teacher's audio).

The loss of each frame and bin: the distance (dB) of the two log magnitudes, the harmonic and the aperiodic one, and of the
phase, which the rule does not change. Each part counts by its share of the sound of the bin.

Only the head trains. The text encoder, the durations, the pitch, the voicing and the acoustic stack stay as they are. Half
of the clips have the recorded prosody, and half have the prosody that the voice gives itself.

A run resumes from latest.pt in its folder. The checkpoints keep the critics and the mel head of the start, so
`aula_voice.train --init-from ... --init-critics` can go on from them, with no rule.
"""

import argparse
import copy
import dataclasses
import json
import math
import time
from pathlib import Path

import torch

from .config import Config
from .dataset import BucketSampler, Clips, collate
from .model import Student
from .movement import movement_change
from .train import atomic_save

DB = 20 / math.log(10)   # dB of a magnitude for each unit of its logarithm
SHARE = 0.1   # what a part counts at least
PHASE = 10.0   # the weight of 1 - cos(phase error) beside 1 dB
KEPT = ("format", "critics", "prosody_critic", "recipe", "datasets")   # of the start, for a later run of aula_voice.train


class RuleTeacher:
    """The frozen head with the rule, and the comparison of the student's head with it."""

    def __init__(self, model, rule):
        self.model = model.eval().requires_grad_(False)
        self.head = copy.deepcopy(model.head)
        self.config = dataclasses.replace(model.config, envelope_movement=rule)

    @torch.no_grad()
    def inputs(self, batch, own):
        """The input of the head, (hidden, condition, mask). `own` [B]: the rows with the voice's own prosody."""
        m = self.model
        hidden, token_mask = m.encode(batch["tokens"], batch["token_lengths"], batch["speakers"])
        frames, mask, _, _ = m.expand(hidden, batch["durations"], token_mask, batch["speakers"])
        prosody_hidden, prediction = m.predict_prosody(frames, mask)
        condition = torch.where(own[:, None, None], m.hard_prosody(prediction), batch["prosody"])
        acoustic = m.acoustic_stack((prosody_hidden + m.prosody_projection(condition)) * mask[..., None], mask)
        return acoustic, condition, mask

    def compare(self, hidden, condition, mask):
        """(loss, terms) of the student's head. The terms are sums over the voiced frames, for `report`."""
        with torch.no_grad():
            old, old_phase, (old_noise,), _ = self.head.parts(hidden, condition, mask)
            change = movement_change(self.config, old, old_noise, condition, mask)
            target, target_noise = old + change, old_noise + change
            share = torch.sigmoid(target - target_noise)
            weights = share + SHARE, 1 - share + SHARE
        new, phase, (new_noise,), _ = self.model.head.parts(hidden, condition, mask)
        turn = 1 - torch.cos(phase - old_phase)
        error, noise_error = DB * (new - target), DB * (new_noise - target_noise)
        each = (weights[0] * (error.abs() + PHASE * turn) + weights[1] * noise_error.abs()).mean(-1)
        loss = each[mask].mean()
        with torch.no_grad():
            voiced, change = mask & (condition[..., 1] >= 0.5), DB * change
            made = weights[0] * (DB * (new - old)) + weights[1] * (DB * (new_noise - old_noise))
            made = made / (weights[0] + weights[1])   # the student's own change, of the two parts together

            def total(value):
                return value.mean(-1)[voiced].sum()

            terms = {"frames": voiced.sum(), "before": total(change.abs()),
                     "after": total((weights[0] * error.abs() + weights[1] * noise_error.abs()) / (weights[0] + weights[1])),
                     "turn": total(weights[0] * turn) / (1 + SHARE), "change_change": total(change.square()),
                     "made_change": total(made * change), "made_made": total(made.square())}
        return loss, terms


def report(terms):
    """The mean distance (dB) to the target with no change and now, the size of the student's change along the right one
    (1: all of it), and the correlation of the two."""
    n = terms["frames"]
    return {"distance_before": terms["before"] / n, "distance": terms["after"] / n, "phase_error": terms["turn"] / n,
            "learned": terms["made_change"] / terms["change_change"],
            "same": terms["made_change"] / math.sqrt(terms["change_change"] * terms["made_made"] + 1e-12)}


def start(path):
    """(the state of a checkpoint, its Student with Config.breath_noise and no rule)"""
    state = torch.load(path, map_location="cpu", weights_only=True)
    config = Config.from_dict(state["config"])
    config = dataclasses.replace(config, breath_noise=config.unvoiced_noise > 0, envelope_movement=0.0)
    model = Student(config)
    model.load_state_dict(state["model"])
    return state, model


def validate(teacher, clips, indices, device):
    """The report on validation clips: half with the recorded prosody, half with the voice's own."""
    total = {}
    with torch.no_grad():
        for first in range(0, len(indices), 8):
            batch = collate([clips[i] for i in indices[first:first + 8]], device)
            own = torch.arange(len(batch["tokens"]), device=device) % 2 == 0
            for key, value in teacher.compare(*teacher.inputs(batch, own))[1].items():
                total[key] = total.get(key, 0.0) + float(value)
    return {f"validation_{key}": value for key, value in report(total).items()}


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="A data folder made by aula_voice.data")
    p.add_argument("--init-from", type=Path, required=True, help="The checkpoint of the voice")
    p.add_argument("--rule", type=float, required=True, help="Config.envelope_movement of the target (dB)")
    p.add_argument("--out", type=Path, required=True, help="The run folder")
    p.add_argument("--steps", type=int, default=5000, help="The learning rate falls to 0 at the end (a cosine)")
    p.add_argument("--learning-rate", type=float, default=1e-4, help="A larger one (3e-4) disturbs the phase")
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--batch-frames", type=int, default=12800)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--device", default="cuda")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    state, model = start(args.init_from)
    teacher = RuleTeacher(model.to(device), args.rule)
    model.head.requires_grad_(True)
    clips = {split: Clips(args.data, split, model.config, preload=False, pitch_labels="exact") for split in ("train", "validation")}
    sampler = BucketSampler(clips["train"].lengths, args.batch_frames, 16, args.seed)
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=args.learning_rate, betas=(0.9, 0.99), weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / args.warmup)
                                                  * 0.5 * (1 + math.cos(math.pi * min(1.0, step / args.steps))))
    recipe = {"rule": args.rule, "steps": args.steps, "learning_rate": args.learning_rate, "warmup": args.warmup,
              "batch_frames": args.batch_frames, "seed": args.seed}
    step, latest = 0, args.out / "latest.pt"
    if latest.is_file():
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        if saved["learn_rule"] != recipe:
            raise SystemExit(f"{latest} has other settings: {saved['learn_rule']}")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        sampler.load_state(saved["sampler"])
        step = saved["step"]

    def save(path):
        weights = model.state_dict()
        system = {k: weights[k.removeprefix("model.")] if k.startswith("model.") else v for k, v in state["system"].items()}
        atomic_save({**{k: state[k] for k in KEPT if k in state}, "config": model.config.to_dict(), "model": weights,
                     "system": system, "step": step, "learn_rule": recipe, "optimizer": optimizer.state_dict(),
                     "scheduler": scheduler.state_dict(), "sampler": sampler.state()}, path)

    def write(record):
        line = json.dumps({"step": step, **record})
        print(line, flush=True)
        with (args.out / "metrics.jsonl").open("a") as stream:
            stream.write(line + "\n")

    indices = list(range(min(64, len(clips["validation"]))))
    write({"event": "start", **validate(teacher, clips["validation"], indices, device)})
    total, began = {}, time.monotonic()
    while step < args.steps:
        batch = collate([clips["train"][i] for i in sampler.next()], device)
        # Each second row, in turn: no random number, so a resumed run is the same.
        own = (torch.arange(len(batch["tokens"]), device=device) + step) % 2 == 0
        loss, terms = teacher.compare(*teacher.inputs(batch, own))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.head.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        step += 1
        for key, value in {**terms, "loss": loss.detach()}.items():
            total[key] = total.get(key, 0.0) + value
        if step % 50 == 0 or step == args.steps:
            values = {key: float(value) for key, value in total.items()}
            count = step % 50 or 50
            write({"loss": values.pop("loss") / count, **report(values), "steps_per_second": count / (time.monotonic() - began)})
            total, began = {}, time.monotonic()
        if step % args.eval_every == 0 or step == args.steps:
            write(validate(teacher, clips["validation"], indices, device))
        if step % args.save_every == 0 or step == args.steps:
            save(latest)
    save(args.out / f"milestone-{step:08d}.pt")


if __name__ == "__main__":
    main()
