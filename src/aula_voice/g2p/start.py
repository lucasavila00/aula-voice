"""The start of a voice that reads the phonemes of this G2P, from a voice that reads those of misaki or eSpeak NG
(issues #189 and #199), or from a voice of another language (issue #192). A step of the pretraining.

    .venv/bin/python -m aula_voice.g2p.start <checkpoint> <new checkpoint> [--short-critic <checkpoint>] [--language es-419]

The token table stays Kokoro's: it has each symbol of the G2P. A row that both G2Ps use for the same sound stays.
`START` gives the other rows, for the language of the checkpoint. The new checkpoint is for `aula_voice.pretrain
--init-from`: it has no optimizer. Only the token table changes.

--language: the new voice speaks this language, and the checkpoint is George, who reads this G2P already. `NEW` gives the rows of the sounds that
English does not have. All else starts as in George: the sound part, the networks of the pitch and of the lengths, and both text parts. The layer
of the language model (Config.text_states) starts at 0, because the language model is another one.

--short-critic: the critics of the Dora voices have no network at the FFT 256, which `--short-windows` needs. It comes
from this checkpoint of another voice.
"""

import argparse
from pathlib import Path

import torch

from ..config import AULA_EN, AULA_ES, LANGUAGE_EN, LANGUAGE_ES, LANGUAGE_PT
from ..text import VOCAB

# For each language, a symbol of the G2P -> the symbols whose mean row it starts from.
_MARKS = {"…": ".", "—": ",", "(": ",", ")": ","}
START = {
    LANGUAGE_EN: {
        "æ": "a",  # misaki writes the vowel of "cat" as "a"
        "a": "IW",  # so "a" is a new sound here: the start of "eye" and "how"
        "e": "A",  # only in the vowel of "day"
        "x": "k",  # "loch"
        "…": ".",
        "\u0303": "ː",  # a mark that changes the vowel before it
    },
    LANGUAGE_PT: {
        "ɐ": "æɐ",  # eSpeak NG writes the last vowel of "casa" as "æ", and only the nasal one as "ɐ"
        "ɪ": "y",  # the last vowel of "leite"
        "ʎ": "lj",  # "filho"
        "“": '"', "”": '"', **_MARKS,
    },
    LANGUAGE_ES: {
        "b": "bβ", "d": "dð", "ɡ": "ɡɣ",  # one symbol for the hard and the soft sound
        "ʝ": "ʝj",  # "mayor"
        **_MARKS,
    },
}
# The same for a voice that starts from George. The other sounds and all the marks have the row of the same symbol in English.
NEW = {
    LANGUAGE_ES: {
        "o": "ɔ",
        "x": "hk",  # "jota"
        "ɲ": "nj",  # "año"
        "ɾ": "dɹ",  # "pero"
        "r": "ɹɾ",  # "perro"
        "ʝ": "ʤj",  # "mayo"
    },
}
G2P = {LANGUAGE_ES: AULA_ES}
TABLES = ("tokens.weight", "reading_tokens.weight")
SHORT = "networks.8."  # the critic at the FFT 256: the last one


def start_rows(table: torch.Tensor, language: str = LANGUAGE_EN, rows: dict = START) -> torch.Tensor:
    """A copy of the token table [symbols, channels] with the rows of `START` or of `NEW`."""
    out = table.clone()
    for symbol, sources in rows[language].items():
        out[VOCAB[symbol]] = table[[VOCAB[s] for s in sources]].mean(0)
    return out


def other_language(state: dict, language: str) -> dict:
    """The checkpoint `state` of George as the start of a voice that speaks `language`."""
    config = state["config"]
    if config.get("language", LANGUAGE_EN) != LANGUAGE_EN or config.get("g2p") != AULA_EN:
        raise ValueError("--language starts from a voice that reads the English G2P")
    weights = dict(state["model"])
    for name in set(TABLES) & set(weights):
        weights[name] = start_rows(weights[name], language, NEW)
    if "text_states.weight" in weights:
        weights["text_states.weight"] = torch.zeros_like(weights["text_states.weight"])
    return {"format": state["format"], "config": {**config, "language": language, "g2p": G2P[language]}, "model": weights, "step": 0}


def save(value: dict, path: Path) -> None:
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--short-critic", type=Path)
    parser.add_argument("--language", choices=tuple(NEW))
    args = parser.parse_args(argv)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if args.language:
        save(other_language(state, args.language), args.out)
        print(f"{args.out}: {args.language}, new rows for {' '.join(NEW[args.language])}")
        return
    names = ("format", "config", "step", "model", "system", "critics", "prosody_critic")
    kept = {name: state[name] for name in names if name in state}
    language = state["config"].get("language", LANGUAGE_EN)
    table = start_rows(state["model"]["tokens.weight"], language)
    kept["model"]["tokens.weight"] = kept["system"]["model.tokens.weight"] = table
    if args.short_critic:
        if any(name.startswith(SHORT) for name in kept["critics"]):
            raise ValueError(f"{args.checkpoint} already has the critic at the FFT 256")
        other = torch.load(args.short_critic, map_location="cpu", weights_only=True)["critics"]
        kept["critics"] = {**kept["critics"], **{name: value for name, value in other.items() if name.startswith(SHORT)}}
    save(kept, args.out)
    print(f"{args.out}: new rows for {' '.join(START[language])}")


if __name__ == "__main__":
    main()
