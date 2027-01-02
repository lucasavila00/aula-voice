"""Align a voice that samples (aula_voice.flow): it learns which of its own ways to say a text to prefer. It comes after the pretraining.

    python -m aula_voice.align --voice <joined checkpoint> --g2p <g2p.safetensors> --text-model <folder> <scale.pt> \\
        --texts <texts.jsonl>... [--paragraphs <texts.jsonl>...] [--language en] --out <run folder>

The teacher was recorded with a new start for each text, so a voice that samples draws a new pitch, range, speed and loudness for
each sentence, and a lesson sounds like many takes. The voice learns one take of each text, which is lively and has the levels of its kind. No recording is needed:

1. The texts are cut into the sentences that aula speaks, and the texts of --paragraphs with more than one sentence stay whole. --samples samples of the voice give the average length of each token,
   and then, on these lengths, the takes: the pitch, the voicing and the energy of each frame. They are in <out>/takes, in parts, so a stop loses only one part.
2. The target of a text is its liveliest take (`choose`). Each sentence of a kind starts at one level and ends at one level (`even`): its pitch, its loudness and its
   brightness. Without this rule the sentences sound like takes of different days. In a paragraph each sentence has the levels that it has alone.
   The levels, and the pace, are those of an energetic take: 1 of 10 takes reaches them.
3. `duration_flow` and `prosody_flow` learn the targets. All other weights stay, so the sound part hears the states that it knows.

With --recordings the teacher gives half of the targets: real melodies, from the same rules (`taught`). The other half are takes of the voice, which are livelier.
In all of them the voice goes on where a word ends in a vowel and the next one starts with one (`links.smooth`). Only `prosody_flow` learns, so the lengths stay.
After each check the melody is compared with that of the teacher (`melody.excess`), and <out>/best.pt is the voice of the best step.

The networks keep their form and their solver, so aula needs no change.

The alignment is three runs. The first one starts from the pretrained voice and learns the takes (--level 0). The second one starts from the voice of the first, with
the takes of the pretrained voice (--takes-of), and also has an error of the levels (`level_error`). The last one starts from the voice of the second, in the same
way, with --recordings.

The levels of the highs stay sampled. They must fit the take. So the pretrained network walks with the pitch, voicing and energy of the take in place of its own
(`held_walk`), and gives the levels that belong to them. The new network learns to give the same levels from the same noise. Their movement stays, and only their level at
the start and at the end changes (`even_levels`). It learns at the times of the solver only, on the points where the solver comes.

A checkpoint is the whole voice, with the running mean of the trained weights. --keep keeps those of some steps. A run resumes from latest.pt in its folder.
"""

import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path
from typing import NamedTuple

import torch

from . import links, meaning, melody
from .config import FLOW, Config
from .dataset import BucketSampler
from .flow import CURVES, DURATION_SEED, STEPS, Flow, grid, text_key
from .g2p.evaluate import outputs
from .g2p.front import MARKS, inputs
from .g2p.model import load_model
from .model import Student
from .levels import SCALE
from .text import VOCAB_SIZE, tokenize
from .pretrain import atomic_save

SYSTEM = "align"
EMA = 0.999
PART = 1024   # sentences in a file of the targets
HELD = 500   # the sentences that no training reads
LONGEST = 512   # tokens: `max_tokens` of the voice
LEVEL = 4   # the weight of the error of the levels (`level_error`). With 20 the stress and the movement inside the words get weaker
PARAGRAPHS = 0.25   # the part of the paragraphs in the takes of the voice beside the recordings
PICKS = 2   # calls of the solver for each sentence of a step
END = 40   # voiced frames, 0.5 s: the end of a sentence
BEND = 3   # semitones: the end of a take can move so much against its start, and it still sounds like one take
REACH = 0.9   # an energetic level is one that 1 of 10 takes reaches
WAYS = 8   # the takes of the voice that `melody_error` compares with those of the teacher
COMPARED = 120   # the recorded texts of `melody_error`, which no training reads, with TAKES recordings or more
TAKES = 4
STEADY = 1.25   # the level of a sentence can change so much more from noise to noise than in the voice at the start
SLOW, QUIET, DULL, UNCLEAR = 0.06, 1.0, 1.5, 0.1   # a share, dB, dB, a share of the sounds: how far a recording can be from the middle one of its text
MIDDLE = range(8, 23)   # words: the sentences of a kind that give its level
SEMITONES, DECIBELS = 12 / math.log(2), 20 / math.log(10)
LEVEL_DECIBELS = SCALE * 10 / math.log(10)   # the levels of the highs are log powers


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
    reader = load_model(g2p)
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
    # The held sentences are the first part: the voice is measured on them.
    for number, part in enumerate([0, *range(HELD, len(texts), PART)]):
        path, some = folder / f"{number:04d}.pt", texts[part:part + PART if number else HELD]
        made = [name, args.samples, some]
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
            size = max(1, args.batch_samples // (args.samples * 6 * len(items[first]["tokens"])))
            batch = items[first:first + size]
            with torch.autocast(device.type, torch.float16, enabled=device.type == "cuda"):
                for item, (lengths, takes) in zip(batch, sample(reading, batch, args.samples, generator), strict=True):
                    item["lengths"], item["takes"] = lengths, takes
            first += size
        atomic_save({"made": made, "items": items}, path)
        out += items
        print(json.dumps({"takes": len(out), "of": len(texts), "seconds": round(time.monotonic() - began)}), flush=True)
    return out


def ends(voiced):
    """(the voiced frames before the end of a sentence, those of its end, the way from the start to the end [frames]). The end is the last END voiced frames,
    or half of a short sentence. The way is 0, then it goes to 1 as a smooth curve in the END voiced frames before the end, and then it is 1."""
    places = voiced.nonzero()[:, 0]
    cut = len(places) - min(END, len(places) // 2)
    body, tail = places[:cut], places[cut:]
    if not len(tail):
        return body, tail, torch.zeros(len(voiced))
    first = int(body[max(0, cut - END)])
    way = ((torch.arange(len(voiced)) - first) / (int(tail[0]) - first)).clamp(0, 1)
    return body, tail, way * way * (3 - 2 * way)


def measures(takes, text):
    """(the kind of the sentence, its level at the start and at the end [2, takes], its range [takes]), semitones. The kind: a statement, an exclamation, or a
    question that rises or falls at its end. The range is of the pitch before the end: the choice would take the rise from a question."""
    takes = takes.float()
    pitch = (takes[..., 0] * SEMITONES).T   # [frames, takes]
    body, tail, _ = ends((takes[..., 1] > 0).float().mean(0) > 0.5)
    level = torch.stack([pitch[part].mean(0) if len(part) else pitch.mean(0) for part in (body, tail if len(tail) else body)])
    end = text.rstrip(" \"'”’»)")[-1:]
    kind = "exclamation" if end == "!" else "statement" if end != "?" else "rising" if level[1].mean() > level[0].mean() else "falling"
    return kind, level, (pitch[body] - level[0]).square().mean(0).sqrt() if len(body) else torch.zeros(len(takes))


def levels(rows):
    """{kind: its level at the start and at the end [2, curves]} from (kind, number of words, level [2, curves]) of each sentence: the median of the sentences of
    MIDDLE, so a short and a long sentence have one level."""
    kinds = {}
    for kind, words, level in rows:
        kinds.setdefault(kind, ([], []))[words not in MIDDLE].append(level)
    return {kind: torch.stack(middle or others).median(0).values for kind, (middle, others) in kinds.items()}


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


def evener(voiced, places):
    """(mean [2 x sentences, frames], move [frames, 2 x sentences]) of a text, for `even`. `mean @ x` is the level of the start and of the end of each
    sentence. `move @ error` is a smooth curve that changes these levels by exactly `error`. It goes from one sentence to the next one in the pause."""
    mean, shape = torch.zeros(2 * len(places), len(voiced)), torch.zeros(len(voiced), 2 * len(places))
    for i, (_, first, end, after) in enumerate(places):
        *parts, way = ends(voiced[first:end])
        for row, part in zip((2 * i, 2 * i + 1), parts):
            mean[row, first + part] = 1 / max(1, len(part))
        shape[first:end, 2 * i], shape[first:end, 2 * i + 1] = 1 - way, way
        if after > end:
            way = (torch.arange(after - end) + 0.5) / (after - end) if i + 1 < len(places) else torch.zeros(after - end)
            shape[end:after, 2 * i + 1] = 1 - way
            if i + 1 < len(places):
                shape[end:after, 2 * i + 2] = way
    return mean, shape @ torch.linalg.pinv(mean @ shape)


def even(x, evener_, goal, floor=None):
    """x [frames, curves] with the level `goal` [2 x sentences, curves] at the start and at the end of each sentence: the one rule for the pitch, the loudness
    and the brightness. Where the goal of an end is not a number, the end moves with its start. `floor`: x comes near to it and does not go below it,
    with no corner, so the move makes no step there."""
    mean, move = evener_
    total, y, one = 0, x, goal.isnan()
    for _ in range(1 if floor is None else 8):   # again, because the floor holds a part back
        error = goal - mean @ y
        total = total + torch.where(one, error.roll(1, 0), error)
        y = x + move @ total
        if floor is not None:
            y = floor + torch.nn.functional.softplus((y - floor) * SEMITONES) / SEMITONES
    return y


def token_of_frame(item):
    return item["tokens"].repeat_interleave(whole(item["lengths"]))


def normal_of_tokens(values, tokens):
    """[tokens of the voice, curves]: the mean of the frames [frames, curves] of each token. An "s" is brighter than an "m", and that is no fault of a take."""
    size, centre = VOCAB_SIZE, values.mean(0)
    total = torch.zeros(size, values.shape[1]).index_add(0, tokens, values) + 20 * centre
    return total / (torch.bincount(tokens, minlength=size)[:, None] + 20)


def goals_of(level, kinds):
    return torch.cat([level[kind] for kind in kinds])


def life(takes):
    """[takes, 3]: how lively each take is, where the range does not show it: the movement of the pitch inside the words and its speed, and the strength of
    the stress. The movement is that around the mean of the voiced frames in 0.5 s."""
    takes = takes.float()
    on = (takes[..., 1] > 0).float()
    near = lambda x: torch.nn.functional.avg_pool1d((x * on)[:, None], END + 1, 1, END // 2)[:, 0]   # noqa: E731
    mean = lambda x, m: (x * m).sum(-1) / m.sum(-1).clamp_min(1)   # noqa: E731
    fast = [x - near(x) / near(torch.ones_like(x)).clamp_min(1e-6) for x in (takes[..., 0], takes[..., 2])]
    inside, stress = (mean((x - mean(x, on)[:, None]).square(), on).sqrt() for x in fast)
    return torch.stack((inside, mean(takes[..., 0].diff(dim=-1).abs(), on[:, 1:] * on[:, :-1]), stress), dim=-1)


def lively(takes, found, some):
    """[takes, sentences, 4]: how lively each sentence of each take is: its `life`, and its range. A sentence with no sound is left out."""
    return torch.stack([torch.cat((life(takes[:, first:end]), wide[:, None]), dim=-1)
                        for (_, _, wide), (_, first, end, _) in zip(found, some, strict=True) if end > first], dim=1)


def bends(found, wanted):
    """[takes]: the largest move of an end against its start, to the levels `wanted`. An end that moves with its start has no bend."""
    moves = (wanted - torch.cat([level for _, level, _ in found])).nan_to_num()
    return torch.stack([(end - start if goal.isfinite() else 0 * start).abs() for start, end, goal in zip(moves[::2], moves[1::2], wanted[1::2, 0])]).amax(0)


def liveliest(each, bend=None):
    """The number of the take with the most life and range (`lively`), of those whose end needs no extreme move against its start. That of a text with more than
    one sentence is the mean of its sentences."""
    scores = ((each - each.mean(0)) / each.std(0, correction=0).clamp_min(1e-6)).mean(dim=(1, 2))
    if bend is not None:
        scores = scores.masked_fill(bend > max(BEND, bend.sort().values[(len(bend) - 1) // 2]), -torch.inf)
    return int(scores.argmax())


def faster(item, curves, pace):
    """Each token of the text is `pace` times as fast, and the curves [frames, curves] with it."""
    before = whole(item["lengths"])
    item["lengths"] = (item["lengths"] / pace * 64).round() / 64   # sums of these are exact, so `whole` gives the same frames on each device
    after = whole(item["lengths"])
    first = before.cumsum(0) - before
    at = torch.cat([start + ((torch.arange(n) + 0.5) * m / n).long() for start, n, m in zip(first.tolist(), after.tolist(), before.tolist())])
    return curves[at]


@torch.inference_mode()
def energy_of(voice, items, device, some=512, ways=16):
    """(pace, brightness) of an energetic take of the pretrained voice against its mean take of the same text: REACH of its takes are slower, and REACH are less bright.
    The brightness is the highs over the loudness, in their units."""
    reading, flow = Reading(voice, device), voice.prosody_flow
    loudness, generator = DECIBELS * voice.config.energy_scale / LEVEL_DECIBELS, torch.Generator(device).manual_seed(0)
    alone = sorted([item for item in items if len(pieces(item)) == 1][:some], key=lambda item: len(item["tokens"]))
    paces, lights = [], []
    for at in range(0, len(alone), 8):
        batch = alone[at:at + 8]
        with torch.autocast(device.type, torch.float16, enabled=device.type == "cuda"):
            hidden, side, mask = reading.tokens(batch)
            states, frame_mask = reading.frames(hidden, mask, whole(pad([item["lengths"] for item in batch]).to(device)) * mask)
            side, many, states, frames = (x.repeat_interleave(ways, 0) for x in (side, mask, states, frame_mask))
            times = Flow.walk(voice.duration_flow, noises(side, 1, generator) * many[..., None], side, many)[..., 0].float()
            curves = flow.walk(noises(states, len(flow.mean), generator) * frames[..., None], states, frames).float()
        length = (torch.expm1(times.clamp(0, math.log1p(400))).round().clamp_min(1) * many)[:, 1:].sum(-1).log()
        paces.append(length.unflatten(0, (-1, ways)))
        if voice.config.high_levels:
            on = (curves[..., 1] > 0) & frames
            light = curves[..., CURVES:].mean(-1) - curves[..., 2] * loudness
            lights.append(((light * on).sum(-1) / on.sum(-1).clamp_min(1)).unflatten(0, (-1, ways)))
    reach = lambda rows: float((torch.cat(rows) - torch.cat(rows).mean(1, keepdim=True)).flatten().quantile(REACH))   # noqa: E731
    return math.exp(reach([-row for row in paces])), reach(lights) if lights else 0.0


class Goals(NamedTuple):
    """The levels of the targets, from the takes of the voice."""

    plain: dict   # {kind: the normal level of the pitch [2, 1], semitones}
    pitch: dict   # the same of an energetic take
    loud: dict   # {kind: the level of the loudness without what the sounds of the text give}
    normal: torch.Tensor   # the loudness of each token
    floor: torch.Tensor   # the lowest pitch of the voice


def goals_from(items):
    """The levels are those of the sentences that are a text alone. The pitch is higher than the normal one by what 1 of 10 takes reaches."""
    alone = [item for item in items if len(pieces(item)) == 1]
    found = [measures(item["takes"], item["text"]) for item in alone]
    counts = [len(item["text"].split()) for item in alone]
    plain = levels([(kind, count, level.mean(-1, keepdim=True)) for (kind, level, _), count in zip(found, counts)])
    for kind, level in plain.items():
        if kind == "rising":   # its end is its rise, which stays as the voice says it
            level[1] = torch.nan
    away = torch.cat([level[0] - level[0].mean() for _, level, _ in found])[:1 << 24]   # `quantile` takes no more
    some = [(average(item["takes"]).float(), token_of_frame(item)) for item in alone]
    voiced = [curves[:, 1] > 0.5 for curves, _ in some]
    normal = normal_of_tokens(torch.cat([curves[on, 2:3] for (curves, _), on in zip(some, voiced)]), torch.cat([tokens[on] for (_, tokens), on in zip(some, voiced)]))
    loud = levels([(kind, count, evener(on, pieces(item))[0] @ (curves[:, 2:3] - normal[tokens]))
                   for item, (kind, _, _), count, (curves, tokens), on in zip(alone, found, counts, some, voiced)])
    return Goals(plain, {kind: level + away.quantile(REACH) for kind, level in plain.items()}, loud, normal, lowest(items))


def settle(item, take, kinds, goals, pace):
    """Puts in the text its target `curves`: the take [frames, 3], `pace` times as fast, moved to the levels of its kinds at the start and at the end (`even`):
    the pitch, and the loudness without what the sounds of the text give (`normal_of_tokens`)."""
    item["kinds"] = kinds
    curves = faster(item, average(take[None]).float(), pace)
    way, own = evener(curves[:, 1] > 0.5, pieces(item)), goals.normal[token_of_frame(item)]
    curves[:, :1] = even(curves[:, :1], way, goals_of(goals.pitch, kinds) / SEMITONES, goals.floor)
    curves[:, 2:3] = even(curves[:, 2:3] - own, way, goals_of(goals.loud, kinds)) + own
    item["curves"] = curves.half()


def choose(item, goals, pace=1.0, linked=False):
    """Puts in the text its target: its liveliest take (`liveliest`), at its levels (`settle`). It is one take and no average, because an average moves less than
    each of its takes. `linked`: only a take that is smooth in all its links can be the target. Gives False when there is none."""
    takes, some = item["takes"], pieces(item)
    found = [measures(takes[:, first:end], text) for text, first, end, _ in some]
    kinds = [kind for kind, _, _ in found]
    if linked:
        good = links.smooth(takes, item["tokens"].tolist(), whole(item["lengths"]))
        if not good.any():
            return False
        takes, found = takes[good], [(kind, level[:, good], wide[good]) for kind, level, wide in found]
    settle(item, takes[liveliest(lively(takes, found, some), bends(found, goals_of(goals.plain, kinds)))], kinds, goals, pace)
    return True


def usual(sounds):
    """[recordings]: is a recording not much slower, quieter, duller or less clear than the middle one of its text? `sounds`: [recordings, 4] of
    `data.recordings.sound_of`."""
    middle = sounds.quantile(0.5, dim=0)
    length, loud, bright, distance = (sounds - middle).unbind(-1)
    return (length <= SLOW * middle[0]) & (loud >= -QUIET) & (bright >= -DULL) & (distance <= UNCLEAR)


def taught(known, recordings, goals, pace):
    """(the texts with a target from the recordings of the teacher, the goals with their ends). `known`: {text: {text, tokens, known, sentences}}. The target is the
    liveliest recording that is `usual` and smooth in all its links, with its own lengths. The end of the pitch is as far from the start as the teacher has it, in the
    median of each kind: with the distance of the voice, the move of the end would bend these melodies."""
    out, falls = [], {}
    for text, some in recordings.items():
        each = []
        for recording, good in zip(some, usual(torch.stack([recording["sound"] for recording in some])).tolist(), strict=True):
            item, take = {**known[text], "lengths": recording["lengths"]}, recording["curves"][None]
            if good and len(item["lengths"]) == len(item["tokens"]) and links.smooth(take, item["tokens"].tolist(), whole(item["lengths"]))[0]:
                places = pieces(item)
                found = [measures(take[:, first:end], part) for part, first, end, _ in places]
                each.append((item, take[0], found, lively(take, found, places)))
        if each:
            item, take, found, _ = each[liveliest(torch.cat([numbers for *_, numbers in each]))]
            if all(kind in goals.pitch for kind, _, _ in found):
                out.append((item, take, [kind for kind, _, _ in found]))
                for kind, level, _ in found:
                    falls.setdefault(kind, []).append(float(level[1, 0] - level[0, 0]))
    ends = {kind: torch.stack((level[0], level[0] + torch.tensor(falls[kind]).median())) if len(falls.get(kind, ())) >= 50 and level[1].isfinite() else level
            for kind, level in goals.pitch.items()}
    goals = goals._replace(pitch=ends)
    for item, take, kinds in out:
        settle(item, take, kinds, goals, pace)
    return [item for item, *_ in out], goals


def beside(items, frames, goals, pace):
    """Takes of the voice, of about `frames` frames, which are the targets beside those of the teacher: the liveliest smooth ones, of texts in a mixed order."""
    out, order = [], {text: place for place, text in enumerate(mixed([item["text"] for item in items]))}
    for item in sorted(items, key=lambda item: order[item["text"]]):
        if frames <= 0:
            break
        if choose(item, goals, pace, linked=True):
            out.append(item)
            frames -= len(item["curves"])
    return out


@torch.no_grad()
def brighten(reading, first, items, device, more, some=2000):
    """Puts in each text its `bright`: what the levels of the highs must be at the start and at the end of each sentence, as their means
    [2 x sentences, levels], and its `evener`, which the training then does not make again for each step. The brightness is the highs over the loudness, without what the sounds of the text give. Its normal comes from `some` sentences, with the
    levels that the first network gives to their target. `more`: so much brighter than the normal of the kind."""
    loudness = DECIBELS * reading.voice.config.energy_scale / LEVEL_DECIBELS   # the energy in the units of the levels
    alone = sorted([item for item in items if len(item["kinds"]) == 1][:some], key=lambda item: len(item["curves"]))
    generator, rows = torch.Generator(device).manual_seed(0), []
    for at in range(0, len(alone), 16):
        batch = alone[at:at + 16]
        lengths, target = targets_of(batch, device)
        with torch.autocast(device.type, torch.float16, enabled=device.type == "cuda"):
            hidden, _, mask = reading.tokens(batch)
            states, frame_mask = reading.frames(hidden, mask, whole(lengths) * mask)
            units = (target - first.mean[:CURVES]) / first.scale[:CURVES] * frame_mask[..., None]
            found = held_walk(first, noises(states, len(first.mean), generator), states, frame_mask, units)[-1][1][..., CURVES:].float()
        found = (found * first.scale[CURVES:] + first.mean[CURVES:]).cpu()
        rows += [row[:len(item["curves"])] - item["curves"][:, 2:3].float() * loudness for item, row in zip(batch, found)]
    voiced, tokens = [item["curves"][:, 1] > 0.5 for item in alone], [token_of_frame(item) for item in alone]
    normal = normal_of_tokens(torch.cat([row[on] for row, on in zip(rows, voiced)]), torch.cat([row[on] for row, on in zip(tokens, voiced)]))
    goal = levels([(item["kinds"][0], len(item["text"].split()), evener(on, pieces(item))[0] @ (row - normal[said]))
                   for item, on, row, said in zip(alone, voiced, rows, tokens)])
    for item in items:
        mean, move = evener(item["curves"][:, 1] > 0.5, pieces(item))
        own = normal[token_of_frame(item)] + item["curves"][:, 2:3].float() * loudness
        wanted = goals_of({**{kind: goal["statement"] for kind in item["kinds"]}, **goal}, item["kinds"]) + more + mean @ own
        item["bright"] = wanted.half(), mean.T.half(), move.half()


def even_levels(flow, seen, items):
    """The calls of `held_walk` when the levels of the highs have the means `bright` of their texts. The answers of all the calls move by the same curve, so
    the point of a call at the time t moves by t of it: the solver is linear."""
    if "bright" not in items[0]:
        return seen
    last = seen[-1][1][..., CURVES:].float() * flow.scale[CURVES:] + flow.mean[CURVES:]
    wanted, mean, move = zip(*(item["bright"] for item in items))
    wanted = pad(wanted).to(last)
    mean, move = (pad([torch.nn.functional.pad(row, (0, wanted.shape[1] - row.shape[1])) for row in rows]).to(last) for rows in (mean, move))   # the pads are 0
    with torch.autocast(last.device.type, enabled=False):
        moves = move @ (wanted - mean.transpose(1, 2) @ last) / flow.scale[CURVES:]
    moves = torch.nn.functional.pad(moves, (CURVES, 0))
    return [(x + time * moves, end + moves) for time, (x, end) in zip(grid(STEPS), seen)]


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


def level_error(error, items):
    """[curves]: the squared error of the level of each curve at the start and at the end of each sentence, from that of the frames `error` [rows, frames, curves].
    All the targets have the exact levels, so each answer of the network must have them, whatever the noise is. In the error of the frames a level is a very
    small part, and the chance of the takes then goes into the level too."""
    means = [item["bright"][1] for item in items]
    most = max(row.shape[1] for row in means)
    mean = pad([torch.nn.functional.pad(row, (0, most - row.shape[1])) for row in means]).to(error)   # [texts, frames, 2 x sentences]
    there = (mean != 0).any(1).repeat(PICKS, 1)
    return (mean.repeat(PICKS, 1, 1).transpose(1, 2) @ error)[there].square().mean(0)


def loss_of(flow, first, states, mask, target, generator, items=None, level=LEVEL):
    """The squared error of the answers of `flow`, for each curve: PICKS calls of the solver for each row, the last one the most. The levels of the highs
    count as one curve. `first`: the network that gives them for the texts `items`, if there are any. Then the last number is `level` times `level_error`."""
    curves, noise = target.shape[-1], noises(states, len(flow.mean), generator)
    target = (target - flow.mean[:curves]) / flow.scale[:curves] * mask[..., None]
    pick = torch.randint(STEPS + 1, (PICKS, len(states)), generator=generator, device=states.device).clamp_max(STEPS - 1)
    times = torch.tensor(grid(STEPS)[:-1], device=states.device)[pick].flatten()
    if curves == len(flow.mean):   # the solver goes straight from the noise to the target
        end, at = target.repeat(PICKS, 1, 1), times[:, None, None]
        x = (at * end + (1 - at) * noise.repeat(PICKS, 1, 1)) * mask.repeat(PICKS, 1)[..., None]
    else:
        seen = even_levels(first, held_walk(first, noise, states, mask, target), items)
        row = torch.arange(len(states), device=states.device).expand(PICKS, -1)
        x, end = (torch.stack([call[i] for call in seen])[pick, row].flatten(0, 1) for i in (0, 1))
    double = lambda x: x.repeat(PICKS, *[1] * (x.dim() - 1))   # noqa: E731
    away = flow(x, double(states), times, double(mask)).float() - end
    error = away[double(mask)].square().mean(0)
    if len(error) <= CURVES:
        return error
    parts = [error[:CURVES], error[CURVES:].mean(0, keepdim=True)]
    if "bright" in items[0]:
        with torch.autocast(away.device.type, enabled=False):
            levels_ = level_error(away * double(mask)[..., None], items)
        parts.append(level * (levels_[0] + levels_[2] + levels_[CURVES:].mean())[None])   # the voicing has no level
    return torch.cat(parts)


def targets_of(items, device):
    return pad([item["lengths"] for item in items]).to(device), pad([item["curves"] for item in items]).to(device).float()


@torch.no_grad()
def validate(voice, first, items, device, seeds=4):
    """What the voice says of the held sentences by itself, against their targets. The noise is that of speech, with `seeds` seeds. The pitch is on the
    lengths of the target. `levels`: against those of the pretrained network for the pitch of the target and the same noise."""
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
                theirs = even_levels(first, held_walk(first, noise, states, frame_mask, units), batch)[-1][1][..., CURVES:]
                away.append((((found[-1][..., CURVES:] - first.mean[CURVES:]) / first.scale[CURVES:] - theirs).square().mean(-1), theirs.square().mean(-1)))
        times, found = torch.stack(times), torch.stack(found)   # [seeds, B, places(, curves)]
        times = torch.expm1(times).round().clamp_min(1) * mask
        voiced = frame_mask & (target[..., 1] > 0.5)
        both = voiced & (found[..., 1] > 0)
        mean = lambda x, m: (x * m).sum(-1) / m.sum(-1).clamp_min(1)   # noqa: E731
        level = mean(found[..., 0], both)
        wide = (mean((found[..., 0] - level[..., None]).square(), both)).sqrt()
        middle = mean(target[..., 0], voiced)
        speed = lambda x, m: mean(x.diff(dim=-1).abs(), m[..., 1:] & m[..., :-1]) * SEMITONES * 2 * END   # noqa: E731
        each = {
            "pitch_error_semitones": mean((found[..., 0] - target[..., 0]).square(), both).sqrt().mean(0) * SEMITONES,
            "pitch_spread_semitones": level.std(0) * SEMITONES,
            "range_spread_semitones": wide.std(0) * SEMITONES,
            "range_semitones": wide.mean(0) * SEMITONES,
            "range_of_target": mean((target[..., 0] - middle[:, None]).square(), voiced).sqrt() * SEMITONES,
            "pitch_speed": speed(found[..., 0], both).mean(0),   # semitones a second
            "pitch_speed_of_target": speed(target[..., 0], voiced),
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


@torch.no_grad()
def melody_error(voice, items, device):
    """How far the melodies of the voice are from those of the teacher (`melody.excess`), semitones: the mean of the recorded texts `items`."""
    reading, said = Reading(voice, device), [[] for _ in items]
    for at in range(0, len(items), 16):
        batch = items[at:at + 16]
        hidden, side, mask = reading.tokens(batch)
        ids = [item["tokens"].tolist() for item in batch]
        for seed in range(WAYS):
            times = voice.duration_flow.sample(side, mask, [text_key(row, seed, DURATION_SEED) for row in ids])[..., 0].float()
            lengths = torch.expm1(times).round().long().clamp_min(1) * mask
            states, frame_mask = reading.frames(hidden, mask, lengths)
            noise = torch.stack([voice.prosody_flow.noise(states.shape[1], text_key(row, seed)) for row in ids]).to(states)
            curves = voice.prosody_flow.walk(noise * frame_mask[..., None], states, frame_mask).cpu()
            for mine, row, times, curve in zip(said[at:at + 16], ids, lengths.cpu(), curves):
                mine.append(melody.words(row, times[:len(row)], curve))
    away = [melody.excess(mine, item["teacher"]) for mine, item in zip(said, items)]
    return sum(away) / len(away) * SEMITONES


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
    p.add_argument("--samples", type=int, default=16, help="The takes of each text")
    p.add_argument("--takes-of", type=Path, help="The pretrained voice, when --voice is that of the first run: it gives the takes")
    p.add_argument("--takes", type=Path, help="The folder of the takes, so that more runs can use them (default: <out>/takes)")
    p.add_argument("--level", type=float, default=LEVEL, help="The weight of the error of the levels. A run from the pretrained voice first learns the takes with 0: "
                   "a voice that is not near to the levels loses its movement with it")
    p.add_argument("--recordings", type=Path, help="The labels of the recordings of the teacher (aula_voice.data.recordings): the last run, which learns the melodies of the teacher")
    p.add_argument("--targets", type=Path, help="The file of the targets. The first run makes it, and the others with the same texts read it")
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


def with_teacher(args, items, goals, pace, held, device):
    """The targets of the last run from the takes `items` of the voice and the recordings: (the targets that train, the texts of `melody_error`)."""
    recordings = {}
    for path in sorted(args.recordings.glob("*.pt")):
        for recording in torch.load(path, weights_only=True):
            recordings.setdefault(recording["text"], []).append(recording)
    for text in parts_of(args.without, args.language) | held:
        recordings.pop(text, None)
    known = {item["text"]: {name: item[name] for name in ("text", "tokens", "known", "sentences") if name in item} for item in items}
    known |= {item["text"]: item for item in read([text for text in recordings if text not in known], args.g2p, args.text_model, args.language, device)}
    compared = [known[text] for text in mixed([text for text, some in recordings.items() if len(some) >= TAKES])[:COMPARED]]
    for item in compared:
        ids = item["tokens"].tolist()
        item["teacher"] = [melody.words(ids, row["lengths"], row["curves"]) for row in recordings.pop(item["text"]) if len(row["lengths"]) == len(ids)]
    teacher, goals = taught(known, recordings, goals, pace)
    frames, taken = sum(len(item["curves"]) for item in teacher), {item["text"] for item in [*teacher, *compared]} | held
    groups = [[item for item in items if item["text"] not in taken and (len(pieces(item)) > 1) == many] for many in (False, True)]
    shares = (1 - PARAGRAPHS, PARAGRAPHS) if groups[1] else (1, 0)
    return teacher + [item for group, share in zip(groups, shares) for item in beside(group, share * frames, goals, pace)], compared, goals


def targets(args, voice, taken, device):
    """(the texts with their targets, {name: the texts that no training reads}, those of `melody_error`) from the takes of the voice `taken`. They do not
    need the networks of `voice`."""
    takes, items, own, compared = args.takes or args.out / "takes", [], {}, []
    for name, find, paths in (("", sentences, args.texts), ("paragraphs", paragraphs, args.paragraphs)):
        if paths:
            texts = find(paths, args.language, args.without)[:args.limit]
            items += make_takes(args, texts, takes / name, device)
            own[name] = set(texts[:HELD])
    pace, more = energy_of(taken, items, device)
    goals, chosen = goals_from(items), items
    if args.recordings:
        held = set().union(*own.values())
        chosen, compared, goals = with_teacher(args, items, goals, pace, held, device)
        chosen = [item for item in items if item["text"] in held] + chosen
    for item in chosen:
        if "curves" not in item:
            choose(item, goals, pace)
    print(json.dumps({"pace": round(pace, 4), "brighter_db": round(more * LEVEL_DECIBELS, 2), "pitch": {kind: [round(x, 2) for x in level.flatten().tolist()] for kind, level in goals.pitch.items()}}), flush=True)
    if voice.config.high_levels:
        brighten(Reading(voice, device), taken.prosody_flow, chosen, device, more)
    for item in chosen:
        item.pop("takes", None)
    return chosen, own, compared


def best_step(rows):
    """The step of the nearest melodies to the teacher (`melody_error`), from the records of the checks. More steps can make them
    worse. A step is good when its levels are as steady as at the start (STEADY), and when none is, the steadiest one is the best."""
    start, *checks = rows
    limit = STEADY * start["pitch_spread_semitones"]
    return min((row["pitch_spread_semitones"] > limit, row["melody_from_teacher" if row["pitch_spread_semitones"] <= limit else "pitch_spread_semitones"], row["step"])
               for row in checks)[2]


def main(argv=None):
    args = parser().parse_args(argv)
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    voice = load(args.voice, device)
    config = voice.config
    taken = load(args.takes_of or args.voice, device)
    first = taken.prosody_flow   # it knows the levels of all the takes
    if args.targets and args.targets.is_file():
        saved = torch.load(args.targets, weights_only=True)
        items, own, compared = saved["items"], {name: set(some) for name, some in saved["own"].items()}, saved["compared"]
    else:
        items, own, compared = targets(args, voice, taken, device)
        if args.targets:
            atomic_save({"items": items, "own": {name: sorted(some) for name, some in own.items()}, "compared": compared}, args.targets)
    held = {name: [item for item in items if item["text"] in some] for name, some in own.items()}
    items = [item for item in items if not any(item["text"] in some for some in own.values())]

    def check():
        """What the voice says of the held sentences, and of the held paragraphs by their name."""
        found = {name: validate(voice, first, some, device) for name, some in held.items()}
        return {**found.pop(""), **found, **({"melody_from_teacher": round(melody_error(voice, compared, device), 4)} if compared else {})}

    names = ("prosody_flow",) if args.recordings else ("duration_flow", "prosody_flow")
    live = torch.nn.ModuleDict({name: copy.deepcopy(getattr(voice, name)).requires_grad_(True) for name in names}).eval()   # no dropout: the targets have no chance
    reading = Reading(voice, device)
    optimizer = torch.optim.AdamW(live.parameters(), lr=args.learning_rate, betas=(0.9, 0.99), weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / args.warmup)
                                                  * 0.5 * (1 + math.cos(math.pi * min(1.0, step / args.steps))))
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    sampler = BucketSampler([len(item["curves"]) for item in items], args.batch_frames, args.batch_clips, args.seed)
    generator = torch.Generator(device).manual_seed(args.seed)
    recipe = {name: getattr(args, name) for name in ("steps", "learning_rate", "warmup", "batch_frames", "batch_clips", "samples", "limit", "seed", "level")}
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
            loss = loss_of(live["prosody_flow"], first, states, frame_mask, curves, generator, batch, args.level)
            if "duration_flow" in live:
                loss = torch.cat((loss_of(live["duration_flow"], None, side, mask, lengths.log1p()[..., None], generator), loss))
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
            write({"loss": dict(zip(("lengths", "pitch", "voicing", "energy", "highs", "levels")[2 - len(names):], loss)), "steps_per_second": round(count / (time.monotonic() - began), 2),
                   **check()})
            atomic_save({"format": 1, "config": config.to_dict(), "model": voice.state_dict(), "step": step, SYSTEM: recipe, "live": live.state_dict(),
                         "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                         "sampler": sampler.state(), "noise": generator.get_state()}, latest)
            if compared and step == best_step([json.loads(row) for row in (args.out / "metrics.jsonl").read_text().splitlines()]):
                atomic_save({"format": 1, "config": config.to_dict(), "model": voice.state_dict(), "step": step}, args.out / "best.pt")
            total, began = 0.0, time.monotonic()


if __name__ == "__main__":
    main()
