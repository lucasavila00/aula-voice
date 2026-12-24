"""The G2P model: the characters of a sentence to its phonemes, in one pass.

A transformer reads the characters (the blocks of the voice model, `aula_voice.model.Stack`, which aula's engine
already runs). Then each character gets a few slots, one more block lets the slots see each other, and each slot
gives one symbol or nothing. The phonemes are the symbols of the slots in order, without repeats (CTC). There is
no loop over the output, so a sentence costs one pass, and a wrong symbol cannot change the ones after it.

The model file also has the words with more than one pronunciation. For these, `choice.choose` takes one of the list.

The characters, the symbols and the sizes are in the configuration, which is in the model file. A model has one
language. Another language is the same code with other data.
"""

import dataclasses
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from ..model import Stack, length_mask
from .choice import Answer, Known, Shape, choose

BLANK = 0  # the output "nothing"; the input "a character that the training data does not have" and the padding


def slots(character: str) -> int:
    """How many symbols a character can give. "7" is "seven", "W" is "double-u", "x" is /ks/ and "a" is /ˈeɪ/.
    A point can be " dot " and the names of the letters after it: ".js"."""
    if character == ".":
        return 16
    if character.isdigit():
        return 14
    if character.isalpha():
        return 9 if character.isupper() else 3 if character in "aeiouyx" else 2
    return 10 if character in "%£$€" else 2


def fits(text: str, ipa: str) -> bool:
    """CTC needs one slot for each symbol, and one between two equal ones. This counts characters, so it is on the safe side."""
    return len(ipa) + sum(a == b for a, b in zip(ipa, ipa[1:], strict=False)) <= sum(map(slots, text))


@dataclass(frozen=True)
class Config:
    characters: str
    symbols: list[str]  # what a slot can give; a whole vowel is one symbol
    channels: int = 192
    heads: int = 4
    feedforward: int = 768
    kernel: int = 5
    layers: int = 5
    slot_layers: int = 1
    loops: int = 1  # how many times the text goes through the same encoder layers
    dropout: float = 0.1


class G2P(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.readings: dict[str, list[str]] = {}  # `choice.py` puts both in the model file, after the training
        self.known = Known(np.zeros(0, dtype=np.uint8))
        counts = [1, *map(slots, config.characters)]
        self.register_buffer("slot_counts", torch.tensor(counts), persistent=False)
        self.characters = nn.Embedding(len(counts), config.channels, padding_idx=BLANK)
        self.encoder = Stack(config, config.layers)
        if config.loops > 1:
            self.passes = nn.Parameter(torch.zeros(config.loops, config.channels))  # added to the input of each pass
        self.slots = nn.Embedding(max(counts), config.channels)
        self.decoder = Stack(config, config.slot_layers)
        self.out = nn.Linear(config.channels, len(config.symbols) + 1)

    def encode(self, hidden: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        if self.config.loops == 1:
            return self.encoder(hidden, mask)
        for n in range(self.config.loops):
            if self.training and n < self.config.loops - 1:  # calculate it again for the gradient: half of the memory
                hidden = checkpoint(self.encoder, hidden + self.passes[n], mask, use_reentrant=False)
            else:
                hidden = self.encoder(hidden + self.passes[n], mask)
        return hidden

    def forward(self, characters: torch.Tensor, lengths: torch.Tensor | None = None):
        """Characters [B, N] to logits [B, S, symbols + 1] and the slots of each row [B]. `lengths` is None for
        one sentence, with no padding."""
        mask = None if lengths is None else length_mask(lengths, characters.shape[1])
        hidden = self.encode(self.characters(characters), mask)
        counts = self.slot_counts[characters]
        if mask is not None:
            counts = counts * mask
        ends = counts.cumsum(1)
        totals = ends[:, -1]
        size = int(totals.max())
        place = torch.arange(size, device=characters.device).expand(len(characters), size)
        owner = torch.searchsorted(ends, place.contiguous(), right=True).clamp_max(characters.shape[1] - 1)
        within = place - (ends - counts).gather(1, owner)
        slot_mask = None if lengths is None else length_mask(totals, size)
        if slot_mask is not None:
            within = within * slot_mask
        x = hidden.gather(1, owner[..., None].expand(-1, -1, hidden.shape[-1])) + self.slots(within)
        return self.out(self.decoder(x, slot_mask)), totals


class Codec:
    """Text to character ids, and output ids to phonemes."""

    def __init__(self, config: Config):
        self.symbols = config.symbols
        self.shape = Shape(config.symbols)
        self.table = np.zeros(0x110000, dtype=np.uint8)
        for n, character in enumerate(config.characters, 1):
            self.table[ord(character)] = n
        self.symbol_table = {symbol: n for n, symbol in enumerate(config.symbols, 1)}
        self.symbol = re.compile("|".join(map(re.escape, sorted(config.symbols, key=len, reverse=True))) + "|.")

    def encode(self, text: str) -> np.ndarray:
        return self.table[np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32)]

    def encode_symbols(self, ipa: str) -> np.ndarray:
        return np.array([self.symbol_table[symbol] for symbol in self.symbol.findall(ipa)], dtype=np.uint8)

    def decode(self, best: np.ndarray) -> str:
        """The phonemes of the best output of each slot."""
        keep = (best != BLANK) & (best != np.concatenate(([BLANK], best[:-1])))
        return "".join(self.symbols[n - 1] for n in best[keep])


SCALE = ".scale"


def is_table(name: str) -> bool:
    """True for the weights that have the channel on the last axis. The others have the output channel on the first."""
    return name in ("characters.weight", "slots.weight")


def save_model(model: G2P, path: Path) -> None:
    """The weights in fp16 (safetensors), with the configuration and the list of pronunciations in the header."""
    from safetensors.torch import save_file

    weights = {name: value.detach().to("cpu", torch.float16).contiguous() for name, value in model.state_dict().items()}
    if len(model.known.table):
        weights["known"] = torch.from_numpy(model.known.table)
    config = {name: value for name, value in dataclasses.asdict(model.config).items() if name != "loops" or value > 1}
    header = {"config": config, "readings": model.readings}
    save_file(weights, path, metadata={k: json.dumps(v, ensure_ascii=False, separators=(",", ":")) for k, v in header.items()})


def load_model(path: Path) -> G2P:
    from safetensors import safe_open

    with safe_open(path, "pt") as stream:
        header = {name: json.loads(value) for name, value in stream.metadata().items()}
        model = G2P(Config(**header["config"]))
        model.readings = header.get("readings", {})
        tensors = {name: stream.get_tensor(name) for name in stream.keys()}  # noqa: SIM118
    if "known" in tensors:
        model.known = Known(tensors.pop("known").numpy())
    for name in [name for name in tensors if name.endswith(SCALE)]:  # an int8 file (int8.py)
        weight = name.removesuffix(SCALE)
        scale = tensors.pop(name)
        tensors[weight] = tensors[weight].float() * (scale if is_table(weight) else scale.reshape(-1, *[1] * (tensors[weight].dim() - 1)))
    model.load_state_dict({name: value.float() for name, value in tensors.items()})
    return model.eval()


@torch.inference_mode()
def phonemes(model: G2P, codec: Codec, text: str) -> Answer:
    """The phonemes of `text`, and each word with its place, its phonemes and why they can be wrong."""
    codes = torch.from_numpy(codec.encode(text).astype(np.int64)).to(model.slot_counts.device)
    logits, _ = model(codes[None])
    return answer(model, codec, text, codes, logits[0])


def answer(model: G2P, codec: Codec, text: str, codes: torch.Tensor, logits: torch.Tensor) -> Answer:
    """The phonemes of `text` from the logits [S, symbols + 1] of its slots."""
    slots = model.slot_counts[codes].cpu().numpy()
    return choose(text, logits.float().log_softmax(-1).cpu().numpy(), slots, codec, model.readings, model.known)
