"""Teach the network of the pitch and of the levels of the highs (flow.ProsodyFlow) with the curves that it gives in speech. A step of the pretraining.

    python -m aula_voice.learn_curves --data <set folder> --init-from <checkpoint of learn_reading> --text-states <folder> --out <run folder>

The loss of the flow (learn_flow.flow_loss) sees one call of the network at a time. A network that learns only with it gives the levels too little slow
movement. Here the solver runs as in speech, with all its calls, from random noise and with the lengths of the teacher. The losses:

| Loss | What it does |
| --- | --- |
| flow | The loss of the flow, the anchor of all the curves |
| keep | The pitch, the voicing and the energy stay those that the first network gives from the same noise |
| hold | The mean of each band in a clip, its loud frames and the slow movement of three groups of bands (`kept_levels`) stay those of the first network from the same noise, moved by what that network has too much or too little on average. So a sentence keeps its level, and the voiced S and Z keep their peaks |
| spread | The power of each piece of the shape (`pieces`: slow or fast in time, wide or narrow over the bands) goes to that of the teacher. A step has few clips, so a running mean over about 20 steps says which way and how hard |
| critic | Small critics tell the levels of the teacher from those of the network, in windows of about 0.1, 0.4 and 1.6 s. The right power alone could come with a wrong movement |

Only `prosody_flow` trains. A checkpoint has the running mean of its weights. The same command resumes from latest.pt in the run folder.
"""

import argparse
import copy
import dataclasses
import json
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .dataset import BucketSampler, Clips
from .flow import CURVES, STEPS, Flow, shift
from .learn_flow import CURVE_NAMES, flow_loss
from .learn_reading import Split, join, start
from .levels import LOW as NARROW
from .levels import SCALE
from .pretrain import atomic_save

SYSTEM = "learn_curves"
WIDE, LOW = NARROW[2], 20   # the levels of 200 Hz, and those of them from 5 to 9 kHz
PIECES = ("slow_wide", "slow_narrow", "fast_wide", "fast_narrow", "clip")
FLOW, KEEP, HOLD, SPREAD, CRITIC = 2.0, 10.0, 50.0, 1.0, 0.1   # the weights of the losses
FULL = 0.02            # the part of the power that is off from which `spread` pushes with all its weight
CRITIC_FIRST = 200     # steps in which only the critics learn
CRITIC_RAMP = 1000     # steps in which the weight of the critics then rises from 0
CRITIC_RATE = 2e-4
KEEP_MEAN = 0.998      # what the running mean of the weights keeps at each step


def smooth(x, size, weight):
    """The running mean over `size` places of the last axis. `weight`: the places that count."""
    pad = (size // 2, size - 1 - size // 2)

    def mean(y):
        return F.avg_pool1d(F.pad(y.flatten(0, -2)[:, None], pad), size, 1)[:, 0].view(y.shape)

    weight = weight.expand_as(x)
    return mean(x * weight) / mean(weight).clamp_min(1e-3) * weight


def pieces(levels, voiced, middle):
    """[5]: the mean power of each of PIECES from 5 to 9 kHz over the voiced frames. The last one is that of the level of a clip around `middle` [LOW], the
    mean of the teacher. `levels` [B, T, bands], `voiced` [B, T] is 1 or 0."""
    x, on = levels[..., :LOW] - middle, voiced[..., None]
    count = on.sum(1).clamp_min(1)
    level = x.mean(-1, keepdim=True)
    shape = x - level
    shape = (shape - (shape * on).sum(1, keepdim=True) / count[:, None]) * on
    wide = smooth(shape, 7, torch.ones_like(shape))
    out = []
    for part in (wide, shape - wide):
        slow = smooth(part.transpose(1, 2), 9, voiced[:, None]).transpose(1, 2)
        out.append((slow, part - slow))
    total = on.sum().clamp_min(1)
    power = [part.square().mean(-1).sum() / total for part in (out[0][0], out[1][0], out[0][1], out[1][1])]
    clip = ((level * on).sum(1) / count).square()
    return torch.stack((*power, (clip * count).sum() / total))


def grouped(levels):
    """[..., bands] to [..., 3]: the level of 5 to 9, 9 to 12 and 12 to 20 kHz."""
    return torch.stack([part.mean(-1) for part in (levels[..., :LOW], levels[..., LOW:WIDE], levels[..., WIDE:])], -1)


def kept_levels(levels, voiced, power):
    """([B, 2, bands], [B, 3, T]): the mean of each band over the voiced frames of a clip and the level of its mean power, and the level of the three groups over
    about 0.1 s. `power` [bands]: a level times this is the logarithm of a power."""
    on = voiced[..., None]
    count = on.sum(1).clamp_min(1)
    mean = (levels * on).sum(1) / count
    loud = ((levels * power).masked_fill(on == 0, -1e4).logsumexp(1) - count.log()) / power
    return torch.stack((mean, loud.where(on.sum(1) > 0, 0)), 1), smooth(grouped(levels).transpose(1, 2), 9, voiced[:, None])


class Ear(nn.Module):
    """One critic: it hears the curves at 1/`pool` of the frames, and answers for each place."""

    def __init__(self, inputs, pool, width=96):
        super().__init__()
        self.pool = pool
        norm = nn.utils.parametrizations.spectral_norm
        self.layers = nn.ModuleList(norm(nn.Conv1d(a, b, 5 if i < 3 else 1, padding=2 if i < 3 else 0))
                                    for i, (a, b) in enumerate(((inputs, width), (width, width), (width, width), (width, 1))))

    def forward(self, x, on):
        """(the answers, how much each counts). `x` [B, inputs, T], `on` [B, 1, T]."""
        if self.pool > 1:
            share = F.avg_pool1d(on, self.pool)
            x, on = F.avg_pool1d(x * on, self.pool) / share.clamp_min(1e-3), share
            x = x * (on > 0)
        for layer in self.layers[:-1]:
            x = F.leaky_relu(layer(x), 0.2)
        return self.layers[-1](x), on


class Critic(nn.Module):
    def __init__(self, bands):
        super().__init__()
        self.ears = nn.ModuleList(Ear(bands + 3, pool) for pool in (1, 4, 12))

    def forward(self, levels, beside, voiced):
        """`levels` [B, T, bands], `beside` [B, T, 2]: the pitch and the energy."""
        on = voiced[:, None]
        levels = levels - (levels * voiced[..., None]).sum(1, keepdim=True) / voiced.sum(1).clamp_min(1)[:, None, None]   # `hold` has the mean of a clip
        x = torch.cat((levels, beside), -1).transpose(1, 2) * on
        return [ear(torch.cat((x, on), 1), on) for ear in self.ears]


def score(answers, wanted):
    return sum(((a - wanted).square() * on).sum() / on.sum().clamp_min(1) for a, on in answers) / len(answers)


def beside(curves):
    """The pitch and the energy. The critics hear them, but give no push on them."""
    return curves[..., (0, 2)].detach()


def speak(flow, noise, states, mask):
    """The curves from `noise` in the units of the network, where 0 is the middle of the voicing. ProsodyFlow.walk gives other units to the voicing."""
    return (Flow.walk(flow, noise * mask[..., None], states, mask, STEPS) - flow.mean) / flow.scale * mask[..., None]


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("data", "init-from", "text-states", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--learning-rate", type=float, default=5e-5)
    p.add_argument("--batch-frames", type=int, default=6400)
    p.add_argument("--batch-clips", type=int, default=32)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--device", default="cuda")
    return p


def rate(step, steps):
    """A part of the learning rate: it rises for 200 steps, stays, and falls over the last 40% of the run."""
    fall = max(0.05, 0.5 * (1 + math.cos(math.pi * (step / steps - 0.6) / 0.4))) if step >= steps * 0.6 else 1
    return min(1.0, (step + 1) / 200) * fall


def main(argv=None):
    args = parser().parse_args(argv)
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    known = torch.load(args.text_states / "train.pt", weights_only=True)
    one = next(iter(known.values()))
    model, voice = start(args.init_from, (one[0] if isinstance(one, tuple) else one).shape[1])
    model.to(device)
    config = dataclasses.replace(model.config, reading_encoder=True)
    if not config.high_levels:
        raise SystemExit("the voice has no levels of the highs (Config.high_levels)")
    train = Split(model, Clips(args.data, "train", config, preload=False, pitch_labels=None), device, known)
    first, mean = copy.deepcopy(model.prosody_flow), model.prosody_flow
    live = copy.deepcopy(first).requires_grad_(True)   # no dropout: speech has none, and the losses compare what it gives
    critic = Critic(len(first.mean) - CURVES).to(device)
    optimizer = torch.optim.AdamW(live.parameters(), lr=args.learning_rate, betas=(0.5, 0.95), weight_decay=0.01)
    critic_optimizer = torch.optim.AdamW(critic.parameters(), lr=CRITIC_RATE, betas=(0.5, 0.95), weight_decay=0.01)
    sampler = BucketSampler(train.data["prosody"].lengths, args.batch_frames, args.batch_clips, args.seed)
    generator = torch.Generator(device).manual_seed(args.seed)
    levels, voiced = train.data["prosody"].levels[:, :LOW].float(), train.data["prosody"].contours[:, 1] > 0.5
    middle = (levels[voiced].mean(0) - first.mean[CURVES:CURVES + LOW]) / first.scale[CURVES:CURVES + LOW]
    power = SCALE * first.scale[CURVES:]   # kept_levels
    recipe = {name: getattr(args, name) for name in ("steps", "learning_rate", "batch_frames", "batch_clips", "seed")}
    # The running means: how far the power of each piece is off, that of the teacher, and the mean and the mean power of each band of the teacher and of the first network.
    running = {"off": torch.zeros(len(PIECES), device=device), "size": torch.ones(len(PIECES), device=device),
               "means": torch.zeros(2, len(power), device=device), "powers": torch.zeros(2, len(power), device=device)}
    parts = {"mean": mean, "live": live, "critic": critic, "optimizer": optimizer, "critic_optimizer": critic_optimizer}
    step, latest = 0, args.out / "latest.pt"
    if latest.is_file():
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        if saved[SYSTEM] != recipe:
            raise SystemExit(f"{latest} has other settings: {saved[SYSTEM]}")
        for name, part in parts.items():
            part.load_state_dict(saved[name])
        sampler.load_state(saved["sampler"])
        generator.set_state(saved["noise"])
        step, running = saved["step"], {name: value.to(device) for name, value in saved["running"].items()}

    def save(path):
        atomic_save({"format": 1, "config": config.to_dict(), "model": join(voice, model.state_dict()), "step": step, SYSTEM: recipe, "running": running,
                     **{name: part.state_dict() for name, part in parts.items()}, "sampler": sampler.state(), "noise": generator.get_state()}, path)

    totals, began = {}, time.monotonic()
    while step < args.steps:
        with torch.no_grad():
            states, target, mask = train.batches(model, sampler.next(), generator)["prosody"]
            noise = torch.randn(target.shape, generator=generator, device=device)
            before = speak(first, noise, states, mask)
        real = (target - first.mean) / first.scale
        fake = speak(live, noise, states, mask)
        on = ((target[..., 1] > 0.5) & (before[..., 1] > 0) & mask).float()

        critic_optimizer.zero_grad(set_to_none=True)
        lesson = score(critic(real[..., CURVES:], beside(real), on), 1.0) + score(critic(fake[..., CURVES:].detach(), beside(fake), on), 0.0)
        lesson.backward()
        nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
        critic_optimizer.step()

        new = 1 / (step + 1)   # a running mean starts as a plain mean
        real_power, fake_power = pieces(real[..., CURVES:], on, middle), pieces(fake[..., CURVES:], on, middle)
        running["off"] = running["off"].lerp((fake_power - real_power).detach(), max(0.05, new))
        running["size"] = running["size"].lerp(real_power, max(0.01, new))
        apart = (fake_power - real_power) / running["size"]   # a part of the power of the teacher
        now, then, right = (kept_levels(x[..., CURVES:], on, power) for x in (fake, before, real))
        share = on.sum(1) / on.sum()
        running["means"] = running["means"].lerp(torch.stack([(x[0][:, 0] * share[:, None]).sum(0) for x in (right, then)]), max(0.01, new))
        running["powers"] = running["powers"].lerp(torch.stack([((x[0][:, 1] * power).exp() * share[:, None]).sum(0) for x in (right, then)]), max(0.01, new))
        gap = torch.stack((running["means"][0] - running["means"][1], (running["powers"][0] / running["powers"][1]).log() / power))
        times = shift(torch.rand(len(states), generator=generator, device=device))
        flow = flow_loss(live, states, target, mask, times, torch.randn(target.shape, generator=generator, device=device))
        critic.requires_grad_(False)
        losses = {
            "keep": (fake[..., :CURVES] - before[..., :CURVES])[mask].square().mean(0).sum(),
            "spread": (apart * (running["off"] / running["size"] / FULL).clamp(-1, 1))[:4].sum(),   # not the level of a clip: `hold` has it
            "hold": (now[0] - then[0] - gap)[on.sum(1) > 15].square().sum(1).mean()
                    + ((now[1] - then[1] - grouped(gap[0])[:, None]).square().mean(1) * on).sum() / on.sum(),
            "flow": flow.sum(),
            "critic": score(critic(fake[..., CURVES:], beside(fake), on), 1.0),
        }
        critic.requires_grad_(True)
        weights = {"keep": KEEP, "spread": SPREAD, "flow": FLOW, "hold": HOLD, "critic": CRITIC * min(1.0, max(0, step - CRITIC_FIRST) / CRITIC_RAMP)}
        for group in critic_optimizer.param_groups:
            group["lr"] = CRITIC_RATE * rate(step, args.steps)
        if step >= CRITIC_FIRST:
            for group in optimizer.param_groups:
                group["lr"] = args.learning_rate * rate(step - CRITIC_FIRST, args.steps)
            optimizer.zero_grad(set_to_none=True)
            sum(weights[name] * value for name, value in losses.items()).backward()
            nn.utils.clip_grad_norm_(live.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                keep = min(KEEP_MEAN, (step - CRITIC_FIRST + 1) / (step - CRITIC_FIRST + 10))
                for a, b in zip(mean.parameters(), live.parameters()):
                    a.lerp_(b, 1 - keep)
        step += 1
        seen = {**losses, "lesson": lesson, **{f"flow_{n}": v for n, v in zip(CURVE_NAMES, flow)}, **{f"off_{n}": v for n, v in zip(PIECES, apart)}}
        for name, value in seen.items():
            totals[name] = totals.get(name, 0.0) + value.detach()
        if step % args.log_every == 0 or step == args.steps:
            count = step % args.log_every or args.log_every
            line = json.dumps({"step": step, "steps_per_second": round(count / (time.monotonic() - began), 2), **{k: round(float(v) / count, 4) for k, v in totals.items()}})
            print(line, flush=True)
            with (args.out / "metrics.jsonl").open("a") as stream:
                stream.write(line + "\n")
            totals, began = {}, time.monotonic()
        if step % args.save_every == 0 or step == args.steps:
            save(latest)


if __name__ == "__main__":
    main()
