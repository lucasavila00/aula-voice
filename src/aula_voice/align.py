"""Align a voice that samples (aula_voice.flow): it learns which of its own ways to say a text to prefer. It comes after the pretraining.

    python -m aula_voice.align --voice <joined checkpoint> --g2p <g2p.safetensors> --text-model <folder> <scale.pt> \\
        --texts <texts.jsonl>... [--paragraphs <texts.jsonl>...] [--language en] --out <run folder>

The teacher was recorded with a new start for each text, so a voice that samples draws a new pitch, range, speed and loudness for
each sentence, and a lesson sounds like many takes. The average of many samples has none of that chance. No recording is needed:

1. The texts are cut into the sentences that aula speaks, and the texts of --paragraphs with more than one sentence stay whole. --samples samples of the voice give the average length of each token,
   and then, on these lengths, the average pitch (over the samples that are voiced there), share of voiced samples and energy of
   each frame. The takes are in <out>/takes, in parts, so a stop loses only one part.
   The pitch, the voicing and the energy are of all the takes, or of some of them (`choose`).
2. `duration_flow` and `prosody_flow` learn them. All other weights stay, so the sound part hears the states that it knows.

The networks keep their form and their solver, so aula needs no change. From any noise they now go to the one average.

The alignment is two runs. The first one learns the average of all the takes (--choice all). The second one starts from the voice of the first and
learns from the takes of the pretrained voice (--takes-of) with the normal level, and of these the lively ones (--choice lively). The pitch of each
chosen take moves up or down as a whole, so each sentence of a kind has the same level (`levels`). In a paragraph each sentence moves by itself, to the
level that it has alone, and the move changes in the pause between two sentences only (`glide`).

The levels of the highs stay sampled, because their average is a buzz. They must fit the average pitch. So the first network walks
with the average pitch, voicing and energy in place of its own (`held_walk`), and gives the levels that belong to them. The new network
learns to give the same levels from the same noise. It learns at the times of the solver only, on the points where the solver comes.

A checkpoint is the whole voice, with the running mean of the trained weights. --keep keeps those of some steps. A run resumes from latest.pt in its folder.
"""

import argparse
import bisect
import copy
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

import torch

from . import meaning
from .config import FLOW, Config
from .dataset import BucketSampler
from .flow import CURVES, DURATION_SEED, STEPS, Flow, grid, text_key
from .g2p.evaluate import outputs
from .g2p.front import MARKS, inputs
from .g2p.model import load_model
from .model import Student
from .text import tokenize
from .pretrain import atomic_save

SYSTEM = "align"
EMA = 0.999
PART = 1024   # sentences in a file of the targets
HELD, HELD_SAMPLES = 500, 64   # the sentences that no training reads
LONGEST = 512   # tokens: `max_tokens` of the voice
PICKS = 2   # calls of the solver for each sentence of a step
WORDS = (1, 2, 3, 4, 6, 8, 12, 16, 22)   # the last number of words of each class of the length
END = 40   # voiced frames, 0.5 s: the end of a sentence
MIDDLE = range(8, 23)   # words: the sentences of a kind that give its centre
SEMITONES, DECIBELS = 12 / math.log(2), 20 / math.log(10)


def pad(items):
    return torch.nn.utils.rnn.pad_sequence(items, batch_first=True)


def whole(lengths):
    """Whole frames, at least 1 for a token. The ends are rounded and not the lengths, so the sentence keeps its length."""
    ends = lengths.cumsum(-1).round()
    return torch.diff(ends, dim=-1, prepend=ends.new_zeros(*ends.shape[:-1], 1)).long().clamp_min(1)


def sentences(paths, language, without=()):
    """Each different sentence that aula speaks for the texts, in a fixed mixed order."""
    texts = [json.loads(line)["text"] for path in paths for line in path.read_text(encoding="utf-8").splitlines()]
    cut = [part for text in inputs(texts, language) for part in text if any(c.isalnum() for c in part)]   # "..." has nothing to say
    return mixed(set(cut) - parts_of(without, language))


def paragraphs(paths, language, without=()):
    """Each different text of more than one sentence, whole, in a fixed mixed order. None has a sentence of `without`."""
    texts = [json.loads(line)["text"] for path in paths for line in path.read_text(encoding="utf-8").splitlines()]
    skip = parts_of(without, language)
    return mixed({" ".join(text) for text in inputs(texts, language) if len(text) > 1 and not skip.intersection(text)})


def parts_of(paths, language):
    texts = [json.loads(line)["text"] for path in paths for line in path.read_text(encoding="utf-8").splitlines()]
    return {part for text in inputs(texts, language) for part in text} if texts else set()


def mixed(texts):
    return sorted(texts, key=lambda text: hashlib.sha256(text.encode()).digest())


def read(texts, g2p, text_model, language, device):
    """[{text, tokens, known (rows, index), sentences}]: the tokens, what the language model knows of each, and for each sentence its text, its first
    token and the token after its last sound."""
    reader = load_model(g2p).to(device)
    parts = inputs(texts, language)
    different = sorted({part for some in parts for part in some})
    said = dict(zip(different, outputs(reader, different), strict=True))
    rows = []
    for i, text in enumerate(texts):
        phonemes = " ".join(said[part] for part in parts[i])
        rows.append({"id": str(i), "text": text, "phonemes": phonemes, "tokens": [0, len(tokenize(phonemes)) + 2]})
    folder, scale = text_model
    scale = torch.load(scale, map_location="cpu", weights_only=True)
    known = meaning.of_clips(*meaning.load(folder, device), reader, rows, scale["layers"], device, language)[0]
    out = []
    for row in rows:
        few, index = known[row["id"]]
        few = torch.where(few.any(-1, keepdim=True), (few - scale["mean"]) / scale["scale"], 0.0).half()
        item, at, places = {"text": row["text"], "tokens": torch.tensor([0, *tokenize(row["phonemes"]), 0]), "known": (few, index)}, 1, []
        for part in parts[int(row["id"])]:
            ipa = said[part]
            places.append((part, at, at + len(tokenize(ipa.rstrip(MARKS + " ")))))
            at += len(tokenize(ipa)) + 1   # the space
        assert at == len(item["tokens"]), row["text"]
        out.append({**item, "sentences": places})
    return out


class Reading:
    """The text part of a voice: it does not train."""

    def __init__(self, voice, device):
        self.voice, self.device = voice, device
        self.speaker = 0

    @torch.no_grad()
    def tokens(self, items):
        """(the states of the tokens for both sides, those of the network of the lengths, the mask)"""
        tokens = pad([item["tokens"] for item in items]).to(self.device)
        lengths = torch.tensor([len(item["tokens"]) for item in items], device=self.device)
        known = pad([item["known"][0][item["known"][1]] for item in items]).to(self.device).float() if self.voice.config.text_states else None
        voice = torch.full((len(items),), self.speaker, device=self.device)
        hidden, mask = self.voice.encode(tokens, lengths, voice, known)
        return hidden, self.voice.sides(hidden)[1], mask

    @torch.no_grad()
    def frames(self, hidden, mask, durations):
        """(the states of the network of the pitch, the mask of the frames)"""
        voice = torch.full((len(hidden),), self.speaker, device=self.device)
        frames, frame_mask, _, _ = self.voice.expand(hidden, durations, mask, voice)
        stack = self.voice.reading_stack if self.voice.config.reading_encoder else self.voice.prosody_stack
        return stack(self.voice.sides(frames)[1], frame_mask), frame_mask


def load(path, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    config = Config.from_dict(state["config"])
    if (config.prosody, config.durations) != (FLOW, FLOW) or config.lively is not None:
        raise SystemExit(f"{path} is not a voice that samples its pitch and its lengths")
    voice = Student(config)
    voice.load_state_dict(state["model"])
    return voice.to(device).eval().requires_grad_(False)


def noises(like, curves, generator):
    return torch.randn(*like.shape[:2], curves, generator=generator, device=like.device)


@torch.inference_mode()
def sample(reading, items, samples, generator):
    """For each sentence: (the mean frames of its tokens, its takes [samples, frames, 3]: pitch, voicing, energy). All its takes have the mean lengths."""
    voice, n = reading.voice, len(items)
    hidden, states, mask = reading.tokens(items)
    many = lambda x: x.repeat_interleave(samples, 0)   # noqa: E731
    wave = noises(many(states), 1, generator) * many(mask)[..., None]
    lengths = Flow.walk(voice.duration_flow, wave, many(states), many(mask))[..., 0].float()
    lengths = torch.expm1(lengths.clamp(0, math.log1p(400))).round().clamp_min(1) * many(mask)
    mean = lengths.unflatten(0, (n, samples)).mean(1)
    states, frame_mask = reading.frames(hidden, mask, whole(mean) * mask)
    noise = noises(many(states), len(voice.prosody_flow.mean), generator) * many(frame_mask)[..., None]
    curves = voice.prosody_flow.walk(noise, many(states), many(frame_mask))[..., :CURVES].half().unflatten(0, (n, samples)).cpu()
    return [(mean[i, :len(item["tokens"])].cpu(), curves[i, :, :int(frame_mask[i].sum())].clone()) for i, item in enumerate(items)]


def average(takes):
    """[frames, 3]: the pitch (over the takes that are voiced there), the share of voiced takes, the energy."""
    takes = takes.float()
    voiced = (takes[..., 1] > 0).float()
    share = voiced.mean(0)
    pitch = torch.where(share > 0, (takes[..., 0] * voiced).sum(0) / voiced.sum(0).clamp_min(1), takes[..., 0].mean(0))
    return torch.stack((pitch, share, takes[..., 2].mean(0)), dim=-1).half()


def make_takes(args, texts, folder, device):
    """The texts that are not too long, with their takes, from the parts in `folder`."""
    folder.mkdir(parents=True, exist_ok=True)
    path = args.takes_of or args.voice
    with path.open("rb") as stream:
        name = hashlib.file_digest(stream, "sha256").hexdigest()
    reading, out, began = Reading(load(path, device), device), [], time.monotonic()
    # The held sentences are the first part, with more samples: the voice is measured on them.
    for number, part in enumerate([0, *range(HELD, len(texts), PART)]):
        path, some, samples = folder / f"{number:04d}.pt", texts[part:part + PART if number else HELD], args.samples if number else HELD_SAMPLES
        made = [name, samples, some]
        if path.is_file():
            items = torch.load(path, weights_only=True)
            if items["made"] != made:
                raise SystemExit(f"{path} is of another voice, of other texts or of another number of samples")
            out += items["items"]
            continue
        items = [item for item in read(some, args.g2p, args.text_model, args.language, device) if len(item["tokens"]) <= LONGEST]
        items.sort(key=lambda item: len(item["tokens"]))
        generator, first = torch.Generator(device).manual_seed(part), 0
        while first < len(items):   # about the same work for each batch: a token has about 6 frames
            size = max(1, args.batch_samples // (samples * 6 * len(items[first]["tokens"])))
            batch = items[first:first + size]
            with torch.autocast(device.type, torch.float16, enabled=device.type == "cuda"):
                for item, (lengths, takes) in zip(batch, sample(reading, batch, samples, generator), strict=True):
                    item["lengths"], item["takes"] = lengths, takes
            first += size
        atomic_save({"made": made, "items": items}, path)
        out += items
        print(json.dumps({"takes": len(out), "of": len(texts), "seconds": round(time.monotonic() - began)}), flush=True)
    return out


def measures(takes, text, kind=None):
    """(its class, the level of each take, the range of each take), semitones. The class: the kind and the class of the number of words. The kind, if it is not
    given: a statement, an exclamation, or a question that rises or falls at its end. The level is the mean pitch of the sentence. A question that rises
    has the level of the pitch before its last END voiced frames: half of a short one is the rise, so with it the start would be far too low. The range is
    always of the pitch before the end, which is the widest move of a sentence: the choice would take the rise from a question."""
    takes = takes.float()
    voiced = takes[..., 1] > 0
    places = (voiced.float().mean(0) > 0.5).nonzero()[:, 0]
    body, tail = voiced.clone(), torch.zeros_like(voiced)
    if len(places) > 1:
        cut = places[-min(END, len(places) // 2)]
        body[:, cut:], tail[:, cut:] = False, voiced[:, cut:]
    pitch = takes[..., 0] * SEMITONES
    mean = lambda x, m: (x * m).sum(-1) / m.sum(-1).clamp_min(1)   # noqa: E731
    start = mean(pitch, body)
    end = text.rstrip(" \"'”’»)")[-1:]
    kind = kind or ("exclamation" if end == "!" else "statement" if end != "?" else "rising" if mean(pitch, tail).mean() > start.mean() else "falling")
    return (kind, bisect.bisect_left(WORDS, len(text.split()))), start if kind == "rising" else mean(pitch, voiced), mean((pitch - start[:, None]).square(), body).sqrt()


def levels(rows):
    """({class: its normal level}, {kind: the level of its targets}), semitones, from (class, number of words, level) of each sentence. The normal level is
    the median, and it only chooses the takes. The targets of a kind have one level, for short and long sentences: the median of those of MIDDLE."""
    classes, kinds = {}, {}
    for (kind, size), words, level in rows:
        classes.setdefault((kind, size), []).append(level)
        kinds.setdefault(kind, ([], []))[words not in MIDDLE].append(level)
    return ({name: statistics.median(some) for name, some in classes.items()},
            {kind: statistics.median(middle or others) for kind, (middle, others) in kinds.items()})


def lowest(items):
    """The lowest pitch of the voice, in the units of the takes: 0.1% of its voiced frames are lower. From the first take of each sentence."""
    pitch = torch.cat([take[take[:, 1] > 0, 0] for take in (item["takes"][0] for item in items)]).float()
    return pitch.kthvalue(1 + len(pitch) // 1000).values


def pieces(item):
    """For each sentence of a text: (its text, its first frame, the frame after its last sound, the frame after its pause). The first one starts with the
    text, and the last one ends with it."""
    ends = [0, *whole(item["lengths"]).cumsum(0).tolist()]
    parts = item.get("sentences") or [(item["text"], 1, len(item["tokens"]) - 1)]
    firsts = [0, *(ends[first] for _, first, _ in parts[1:]), ends[-1]]
    return [(text, firsts[i], ends[last] if i + 1 < len(parts) else ends[-1], firsts[i + 1]) for i, (text, _, last) in enumerate(parts)]


def glide(moves, places):
    """[..., frames] from the move of each sentence [..., sentences]: it stays in a sentence, and it goes to the next one in the pause between them."""
    times = torch.arange(places[-1][3], dtype=torch.float32) + 0.5
    out = moves[..., :1].expand(*moves.shape[:-1], len(times)).clone()
    for i, (_, _, end, next_) in enumerate(places[:-1]):
        out += (moves[..., i + 1] - moves[..., i])[..., None] * ((times - end) / max(1, next_ - end)).clamp(0, 1)
    return out


def choose(items, choice):
    """Puts the target of each text in its `curves`: the average of all its takes, or of the lively quarter. Each sentence of a chosen take moves by one
    number of semitones (`moves`), so it has the level of its kind and its melody stays. The levels are those of the sentences that are a text alone.
    The end of a sentence is near the lowest pitch of the voice (`lowest`), and it stops there: the voice has no sound for a lower one. The average can have
    a level a little apart from that of its takes, because not all are voiced in each frame. So it moves too, and its level is exact. Gives the levels
    (`levels`)."""
    places = [pieces(item) for item in items]
    found = [[measures(item["takes"][:, first:end], text) for text, first, _, end in some] for item, some in zip(items, places, strict=True)]
    normal, goal = levels([(some[0][0], len(item["text"].split()), float(some[0][1].mean())) for item, some in zip(items, found, strict=True) if len(some) == 1])
    floor = lowest(items)
    for item, some, sentences_ in zip(items, places, found, strict=True):
        takes, many = item["takes"].float(), len(item["takes"])
        names, level, wide = [name for name, _, _ in sentences_], *(torch.stack([row[i] for row in sentences_], -1) for i in (1, 2))   # [takes, sentences]
        item["moves"] = torch.zeros(many, len(some))
        if choice == "lively":
            wanted = torch.tensor([goal[kind] for kind, _ in names])
            nearest = (level - torch.tensor([normal.get(name, goal[name[0]]) for name in names])).abs().mean(-1).argsort()[:many * 3 // 8]
            chosen = nearest[wide.mean(-1)[nearest].argsort(descending=True)[:many // 4]]
            item["moves"], takes = wanted - level[chosen], takes[chosen]
            takes[..., 0] = torch.maximum(takes[..., 0] + glide(item["moves"], some) / SEMITONES, takes[..., 0].clamp_max(floor))
        curves = average(takes).float()
        if choice == "lively":
            spoken = torch.stack((curves[:, 0], curves[:, 1] - 0.5, curves[:, 2]), dim=-1)[None]
            left = [measures(spoken[:, first:end], text, name[0])[1][0] for (text, first, _, end), name in zip(some, names, strict=True)]
            curves[:, 0] += glide(wanted - torch.stack(left), some) / SEMITONES
        item["curves"] = curves.half()
    return normal, goal


@torch.no_grad()
def held_walk(flow, noise, states, mask, target):
    """The calls of the solver when the first curves are `target` (in the units of the network) and the network gives the rest:
    [(x, the answer)], and the last answer is the end."""
    seen = []

    def look(x, end):
        end = torch.cat((target, end[..., target.shape[-1]:].float()), dim=-1) * mask[..., None]
        seen.append((x, end))
        return end

    Flow.walk(flow, noise * mask[..., None], states, mask, look=look)
    return seen


def loss_of(flow, first, states, mask, target, generator):
    """The squared error of the answers of `flow`, for each curve: PICKS calls of the solver for each row, the last one the most. The levels
    count as one curve. `first`: the network that gives the levels, if there are any."""
    curves, noise = target.shape[-1], noises(states, len(flow.mean), generator)
    target = (target - flow.mean[:curves]) / flow.scale[:curves] * mask[..., None]
    pick = torch.randint(STEPS + 1, (PICKS, len(states)), generator=generator, device=states.device).clamp_max(STEPS - 1)
    times = torch.tensor(grid(STEPS)[:-1], device=states.device)[pick].flatten()
    if curves == len(flow.mean):   # the solver goes straight from the noise to the target
        end, at = target.repeat(PICKS, 1, 1), times[:, None, None]
        x = (at * end + (1 - at) * noise.repeat(PICKS, 1, 1)) * mask.repeat(PICKS, 1)[..., None]
    else:
        seen, row = held_walk(first, noise, states, mask, target), torch.arange(len(states), device=states.device).expand(PICKS, -1)
        x, end = (torch.stack([call[i] for call in seen])[pick, row].flatten(0, 1) for i in (0, 1))
    double = lambda x: x.repeat(PICKS, *[1] * (x.dim() - 1))   # noqa: E731
    error = (flow(x, double(states), times, double(mask)).float() - end)[double(mask)].square().mean(0)
    return torch.cat((error[:CURVES], error[CURVES:].mean(0, keepdim=True))) if len(error) > CURVES else error


def targets_of(items, device):
    return pad([item["lengths"] for item in items]).to(device), pad([item["curves"] for item in items]).to(device).float()


@torch.no_grad()
def validate(voice, first, items, device, seeds=4):
    """What the voice says of the held sentences by itself, against the average. The noise is that of speech, with `seeds` seeds. The pitch is on the
    lengths of the target. `levels`: against those of the first network for the average pitch and the same noise."""
    reading, total, count = Reading(voice, device), {}, 0
    order = sorted(items, key=lambda item: len(item["curves"]))
    for at in range(0, len(order), 16):
        batch = order[at:at + 16]
        hidden, side, mask = reading.tokens(batch)
        lengths, target = targets_of(batch, device)
        states, frame_mask = reading.frames(hidden, mask, whole(lengths) * mask)
        ids, found, times, away = [item["tokens"].tolist() for item in batch], [], [], []
        for seed in range(1, seeds + 1):
            times.append(voice.duration_flow.sample(side, mask, [text_key(row, seed, DURATION_SEED) for row in ids])[..., 0])
            noise = torch.stack([voice.prosody_flow.noise(states.shape[1], text_key(row, seed)) for row in ids]).to(states)
            found.append(voice.prosody_flow.walk(noise * frame_mask[..., None], states, frame_mask))
            if voice.config.high_levels:
                units = (target - first.mean[:CURVES]) / first.scale[:CURVES]
                theirs = held_walk(first, noise, states, frame_mask, units)[-1][1][..., CURVES:]
                away.append((((found[-1][..., CURVES:] - first.mean[CURVES:]) / first.scale[CURVES:] - theirs).square().mean(-1), theirs.square().mean(-1)))
        times, found = torch.stack(times), torch.stack(found)   # [seeds, B, places(, curves)]
        times = torch.expm1(times).round().clamp_min(1) * mask
        voiced = frame_mask & (target[..., 1] > 0.5)
        both = voiced & (found[..., 1] > 0)
        mean = lambda x, m: (x * m).sum(-1) / m.sum(-1).clamp_min(1)   # noqa: E731
        level = mean(found[..., 0], both)
        wide = (mean((found[..., 0] - level[..., None]).square(), both)).sqrt()
        middle = mean(target[..., 0], voiced)
        each = {
            "pitch_error_semitones": mean((found[..., 0] - target[..., 0]).square(), both).sqrt().mean(0) * SEMITONES,
            "pitch_spread_semitones": level.std(0) * SEMITONES,
            "range_spread_semitones": wide.std(0) * SEMITONES,
            "range_semitones": wide.mean(0) * SEMITONES,
            "range_of_target": mean((target[..., 0] - middle[:, None]).square(), voiced).sqrt() * SEMITONES,
            "voicing_wrong_percent": 100 * mean(((found[..., 1] > 0) != (target[..., 1] > 0.5)).float(), frame_mask).mean(0),
            "energy_error_db": mean((found[..., 2] - target[..., 2]).square(), frame_mask).sqrt().mean(0) * DECIBELS * voice.config.energy_scale,
            "energy_spread_db": mean(found[..., 2], voiced).std(0) * DECIBELS * voice.config.energy_scale,
            "length_error_frames": mean((times - lengths).abs(), mask).mean(0),
            "speed_spread_percent": 100 * times.sum(-1).log().std(0),
            "speed_against_target_percent": 100 * (times.sum(-1) / lengths.sum(-1) - 1).mean(0)}
        if away:
            each["levels_error"] = torch.stack([mean(a, voiced) / mean(b, voiced) for a, b in away]).mean(0)   # a part of their power
        for name, value in each.items():
            total[name] = total.get(name, 0.0) + float(value.sum())
        count += len(batch)
    return {name: round(value / count, 4) for name, value in total.items()}


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--voice", type=Path, required=True, help="The checkpoint of a voice that samples its pitch and its lengths (aula_voice.join)")
    p.add_argument("--g2p", type=Path, required=True)
    p.add_argument("--text-model", type=Path, nargs=2, metavar=("FOLDER", "SCALE"), required=True, help="As in aula_voice.release")
    p.add_argument("--texts", type=Path, nargs="+", required=True, help="JSON lines with a `text`")
    p.add_argument("--paragraphs", type=Path, nargs="*", default=[], help="JSON lines with a `text`: each one with more than one sentence is also a text, whole")
    p.add_argument("--without", type=Path, nargs="*", default=[], help="JSON lines with a `text`: these sentences are for a test, and no training reads them")
    p.add_argument("--language", choices=("en", "pt", "es"), default="en")
    p.add_argument("--out", type=Path, required=True, help="The run folder")
    p.add_argument("--samples", type=int, default=16, help="The average of a sentence is of so many. The squared error of many sentences has the same lowest point with few or many")
    p.add_argument("--choice", choices=("all", "lively"), default="all", help="The takes that make the target. all: the first run. lively: the second run. Of the 6 of 16 "
                   "whose level is nearest to the normal one, the 4 with the widest pitch. Each one then moves to the exact level")
    p.add_argument("--takes-of", type=Path, help="The voice that gives the takes, when --voice says each text in one way already")
    p.add_argument("--takes", type=Path, help="The folder of the takes, so that more runs can use them (default: <out>/takes)")
    p.add_argument("--limit", type=int, help="Only so many sentences, and so many paragraphs")
    p.add_argument("--steps", type=int, default=20000, help="The learning rate falls to 0 at the end (a cosine)")
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--batch-frames", type=int, default=12800)
    p.add_argument("--batch-clips", type=int, default=64)
    p.add_argument("--batch-samples", type=int, default=60000, help="Frames of all the samples that are made at one time")
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--keep", type=int, nargs="*", default=[], help="The voice of each of these steps stays, as <out>/step-<step>.pt")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--device", default="cuda")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    voice = load(args.voice, device)
    config = voice.config
    first = load(args.takes_of or args.voice, device).prosody_flow   # it knows the levels of all the takes, and not of the average only
    takes, items, own = args.takes or args.out / "takes", [], {}
    for name, find, paths in (("", sentences, args.texts), ("paragraphs", paragraphs, args.paragraphs)):
        if paths:
            texts = find(paths, args.language, args.without)[:args.limit]
            items += make_takes(args, texts, takes / name, device)
            own[name] = set(texts[:HELD])
    choose(items, args.choice)
    for item in items:
        del item["takes"]
    held = {name: [item for item in items if item["text"] in some] for name, some in own.items()}
    items = [item for item in items if not any(item["text"] in some for some in own.values())]

    def check():
        """What the voice says of the held sentences, and of the held paragraphs by their name."""
        found = {name: validate(voice, first, some, device) for name, some in held.items()}
        return {**found.pop(""), **found}

    names = ("duration_flow", "prosody_flow")
    live = torch.nn.ModuleDict({name: copy.deepcopy(getattr(voice, name)).requires_grad_(True) for name in names}).eval()   # no dropout: the targets have no chance
    reading = Reading(voice, device)
    optimizer = torch.optim.AdamW(live.parameters(), lr=args.learning_rate, betas=(0.9, 0.99), weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / args.warmup)
                                                  * 0.5 * (1 + math.cos(math.pi * min(1.0, step / args.steps))))
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    sampler = BucketSampler([len(item["curves"]) for item in items], args.batch_frames, args.batch_clips, args.seed)
    generator = torch.Generator(device).manual_seed(args.seed)
    recipe = {name: getattr(args, name) for name in ("steps", "learning_rate", "warmup", "batch_frames", "batch_clips", "samples", "limit", "seed", "choice")}
    step, latest = 0, args.out / "latest.pt"
    if latest.is_file():
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        if saved[SYSTEM] != recipe:
            raise SystemExit(f"{latest} has other settings: {saved[SYSTEM]}")
        voice.load_state_dict(saved["model"])
        for part, name in ((live, "live"), (optimizer, "optimizer"), (scheduler, "scheduler"), (scaler, "scaler")):
            part.load_state_dict(saved[name])
        sampler.load_state(saved["sampler"])
        generator.set_state(saved["noise"])
        step = saved["step"]

    def write(record):
        line = json.dumps({"step": step, **record})
        print(line, flush=True)
        with (args.out / "metrics.jsonl").open("a") as stream:
            stream.write(line + "\n")

    if not step:
        write({"event": "start", "sentences": len(items), "frames": sum(len(item["curves"]) for item in items), **check()})
    total, began = 0.0, time.monotonic()
    while step < args.steps:
        batch = [items[i] for i in sampler.next()]
        lengths, curves = targets_of(batch, device)
        with torch.autocast(device.type, torch.float16, enabled=device.type == "cuda"):
            hidden, side, mask = reading.tokens(batch)
            states, frame_mask = reading.frames(hidden, mask, whole(lengths) * mask)
            assert frame_mask.shape[1] == curves.shape[1]
            loss = torch.cat((loss_of(live["duration_flow"], None, side, mask, lengths.log1p()[..., None], generator),
                              loss_of(live["prosody_flow"], first, states, frame_mask, curves, generator)))
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss.sum()).backward()
        scaler.unscale_(optimizer)
        for flow in live.values():
            torch.nn.utils.clip_grad_norm_(flow.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        step += 1
        with torch.no_grad():
            keep = min(EMA, step / (step + 10))
            for name in names:
                for mean, value in zip(getattr(voice, name).parameters(), live[name].parameters()):
                    mean.lerp_(value, 1 - keep)
        total = total + loss.detach()
        if step in args.keep:
            atomic_save({"format": 1, "config": config.to_dict(), "model": voice.state_dict(), "step": step}, args.out / f"step-{step:08d}.pt")
        if step % args.eval_every == 0 or step == args.steps:
            count = step % args.eval_every or args.eval_every
            loss = [round(value / count, 5) for value in total.tolist()]
            write({"loss": dict(zip(("lengths", "pitch", "voicing", "energy", "levels"), loss)), "steps_per_second": round(count / (time.monotonic() - began), 2),
                   **check()})
            atomic_save({"format": 1, "config": config.to_dict(), "model": voice.state_dict(), "step": step, SYSTEM: recipe, "live": live.state_dict(),
                         "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                         "sampler": sampler.state(), "noise": generator.get_state()}, latest)
            total, began = 0.0, time.monotonic()


if __name__ == "__main__":
    main()
