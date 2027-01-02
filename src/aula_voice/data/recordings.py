"""The recordings of the teacher that the alignment learns from (aula_voice.align --recordings).

    python -m aula_voice.data.recordings texts --texts <texts.jsonl>... [--without <texts.jsonl>...] --g2p <g2p.safetensors> --out <work>/texts.jsonl
    MING_DTYPE=fp32 <ming venv>/bin/python src/aula_voice/data/ming.py --texts <work>/texts.jsonl --out <work>/render --batch 24 ...
    python -m aula_voice.data.recordings labels --texts <work>/texts.jsonl --render <work>/render --g2p <g2p.safetensors> --set <manifest.json> --out <work>/labels

The teacher says a link of two vowels ("the end", aula_voice.links) in many ways, and stops in some of them. So a text with a link is recorded TAKES times, and the
alignment chooses. Two of three texts have a link. A text without one is recorded one time.

`labels` gives each recording the lengths, the pitch, the voicing and the energy, in the units of a take of the voice, and the numbers that find a bad
recording (`sound_of`). The labels must be of the kind that the
pretrained voice learned, or the voice learns a new border between two sounds too: `--set` is the manifest of its set. Each finished shard of the
render is a file of `--out`, so both steps resume after a stop, and `labels` can run while the teacher speaks. The render can then be deleted.
"""

import argparse
import json
from pathlib import Path

import torch

from ..align import sentences
from ..config import Config
from ..dataset import continuous_pitch
from ..g2p.evaluate import read_texts
from ..g2p.model import load_model
from ..links import links
from ..pretrain import atomic_save
from ..text import tokenize
from . import sound_times
from .ming import SHARD_SIZE
from .said import said
from .teacher import MingTools

TAKES = 8
SHORTEST, LONGEST, LINKS = 12, 95, 2   # letters, and links of a text: of a long text with many links almost no take is smooth in all
BANDS = (0, 250), (3800, 4400), (4400, 5000), (5000, 6500)   # Hz: the lows, and the highs of `sound_of`
LANGUAGES = {"en": "en-GB", "es": "es-419"}


def texts(args):
    found = [text for text in sentences(args.texts, args.language, args.without) if SHORTEST <= len(text) <= LONGEST]
    groups = [], []
    for text, ipa in zip(found, read_texts(load_model(args.g2p), found, args.language), strict=True):
        count = len(links([0, *tokenize(ipa), 0]))
        if count <= LINKS:
            groups[count == 0].append(text)
    linked, plain = (iter(group) for group in groups)
    rows = []
    for number in range(args.count):
        text = next(plain if number % 3 == 2 else linked, None)
        if text is None:
            raise SystemExit(f"these texts give only {number} recorded texts: add texts or ask for fewer (--count)")
        rows += [{"id": f"recorded-{number:05d}-{take}", "text": text, "said": said([text], args.language)[0]} for take in range(1 if number % 3 == 2 else TAKES)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    print(json.dumps({"texts": args.count, "recordings": len(rows)}))


def curves_of(labels, config=Config()):
    """The labels of a clip (prosody.py) in the units of a take of the voice, or None without a voice. Where there is no voice, the pitch goes on in a line."""
    labels = torch.as_tensor(labels)
    if labels[:, 1].sum() < 10:
        return None
    pitch, _ = continuous_pitch(labels[:, 0], labels[:, 1], tolerance=None)
    return torch.stack((pitch, labels[:, 1] * 2 - 1, (labels[:, 2] - config.energy_mean) / config.energy_scale), dim=-1)


def sound_of(audio, durations, distance, config=Config()):
    """[4] of a recording: its length in seconds, its loudness in dB, its brightness in dB (3.8 to 6.5 kHz against the lows under 250 Hz), and how far its sounds
    are from those of its text. `aula_voice.align.usual` compares them in the recordings of one text."""
    ends = [int(end) * config.hop for end in (durations[0], sum(durations[:-1]))]
    said = torch.as_tensor(audio)[ends[0]:ends[1]].double()
    size = config.sample_rate // 40
    power = torch.stft(said, size, size // 5, window=torch.hann_window(size, dtype=said.dtype), center=False, return_complex=True).abs().square()
    hertz = torch.arange(len(power)) * 40
    low, *high = (10 * torch.log10(power[(hertz >= first) & (hertz < last)].mean(0) + 1e-9) for first, last in BANDS)
    spoken = low > low.max() - 25
    return torch.stack((torch.tensor(len(said) / config.sample_rate), 10 * torch.log10(said.square().mean() + 1e-9),
                        (torch.stack(high).mean(0) - low)[spoken].median(), torch.tensor(distance))).float()


def label(tools, row, ids):
    """{text, lengths, curves, sound} of a recording, or None when its sounds are not those of its text."""
    audio, durations, found = tools.take(row, ids, 1.0)
    if durations is None:
        return None
    curves = curves_of(tools.prosody(audio, int(sum(durations))).result()[0])
    return None if curves is None else {"text": row["text"], "lengths": torch.as_tensor(durations).float(), "curves": curves,
                                       "sound": sound_of(audio, durations, found["phone_distance"])}


def labels(args):
    rows = [json.loads(line) for line in args.texts.read_text(encoding="utf-8").splitlines()]
    tools = MingTools(args.render, args.g2p, args.device, rmvpe_dir=args.rmvpe, language=LANGUAGES[args.language],
                      hiss_end=sound_times.has_hiss_end(json.loads(args.set.read_text())))
    args.out.mkdir(parents=True, exist_ok=True)
    for done in sorted(args.render.glob("*/done.json")):
        first, file = int(done.parent.name) * SHARD_SIZE, args.out / f"{done.parent.name}.pt"
        if file.is_file():
            continue
        some = rows[first:first + SHARD_SIZE]
        made = [label(tools, row, runs[0]["ids"]) for row, runs in zip(some, tools.tokens([row["text"] for row in some]), strict=True)]
        atomic_save([item for item in made if item], file)
        print(json.dumps({"shard": file.stem, "recordings": len(some), "refused": made.count(None)}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = p.add_subparsers(dest="command", required=True)
    make, mark = commands.add_parser("texts", help="the list for ming.py"), commands.add_parser("labels", help="the labels of the render")
    make.add_argument("--texts", type=Path, nargs="+", required=True, help="JSON lines with a `text`, as for aula_voice.align")
    make.add_argument("--without", type=Path, nargs="*", default=[], help="As for aula_voice.align")
    make.add_argument("--count", type=int, default=5000, help="The texts to record")
    mark.add_argument("--texts", type=Path, required=True, help="The list that ming.py read")
    mark.add_argument("--render", type=Path, required=True, help="The render folder of ming.py")
    mark.add_argument("--set", type=Path, required=True, help="The manifest.json of the set that the pretrained voice learned from")
    mark.add_argument("--rmvpe", type=Path, default=Path("data/rmvpe"))
    mark.add_argument("--device", default="cuda")
    for command in (make, mark):
        command.add_argument("--g2p", type=Path, required=True)
        command.add_argument("--language", choices=tuple(LANGUAGES), default="en")
        command.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    (texts if args.command == "texts" else labels)(args)


if __name__ == "__main__":
    main()
