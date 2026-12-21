"""The real values of the body of one release on one sentence, for the video "Inside the Body".

    uv run --frozen python -m aula_voice.body_inside FILE

The script runs the released model (`samples.RELEASE`) on the sentence `main` of `samples.SENTENCES`, with
the same modules as `Student.synthesize`, and writes one small JSON file with the values that the video
draws: the first values of the token vectors, the attention of the text encoder, the raw durations, the
place of each frame inside its token, and the output of the last frame stack. That is data, not audio.

The model has no noise input, so each run gives the same file on one machine (one thread).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from .model import rotary_table, rotate
from .samples import RELEASE, SENTENCES, plan, release_dir, tokens
from .text import PAD

VALUES = 24   # the values of each vector that the video draws


def rounded(values, digits=3):
    return np.round(np.asarray(values.detach(), dtype=np.float64), digits).tolist()


def attention_maps(stack, x, mask):
    """The attention of each block of `stack` on [1, N, C], the mean of its heads: a list of [N, N] (row: the
    token that looks), and the output of the stack. The weights are those that
    `scaled_dot_product_attention` uses."""
    maps = []
    table = rotary_table(x.shape[1], stack.width, x.device)
    for block in stack.blocks:
        a = block.attention
        b, t, c = x.shape
        q, k, _ = a.qkv(block.norm1(x)).view(b, t, 3, a.heads, c // a.heads).permute(2, 0, 3, 1, 4)
        score = rotate(q, table) @ rotate(k, table).transpose(-1, -2) / (c // a.heads) ** 0.5
        maps.append(score.softmax(-1).mean(1)[0])
        x = block(x, mask, table)
    return maps, stack.norm(x)


def collect(model, batch):
    """The JSON of the video: a dict."""
    ids = torch.tensor([[PAD, *batch["ids"], PAD]])
    speakers = torch.tensor([0])
    mask = torch.ones(ids.shape, dtype=torch.bool)
    with torch.inference_mode():
        token = model.tokens(ids)
        voice = model.voices(speakers)
        maps, state = attention_maps(model.encoder, token + voice[:, None], mask)
        encoded, _ = model.encode(ids, torch.tensor([ids.shape[1]]), speakers)
        if not torch.allclose(state, encoded, atol=1e-5):
            raise RuntimeError("the steps do not give the state of the encoder")
        raw = torch.expm1(model.duration(encoded, mask)[0, :, 0])
        p = plan(model, batch)
        condition = torch.tensor(np.stack((p.pitch, p.voiced, p.energy), axis=-1), dtype=torch.float32)[None]
        frames = torch.ones(condition.shape[:2], dtype=torch.bool)
        body = model.acoustic_stack(p.hidden + model.prosody_projection(condition), frames)
    return {
        "release": RELEASE["tag"],
        "sentence": SENTENCES["main"],
        "symbols": [None, *p.phonemes, None],
        "ids": ids[0].tolist(),
        "token": rounded(token[0, :, :VALUES]),
        "voice": rounded(voice[0, :VALUES]),
        "state": rounded(encoded[0, :, :VALUES]),
        "attention": [rounded(m) for m in maps],
        "duration_raw": rounded(raw, 2),
        "durations": p.durations.tolist(),
        "body": rounded(body[0, :, :VALUES], 2),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Write the real values of the body for the video")
    parser.add_argument("file", type=Path)
    args = parser.parse_args(argv)
    from .release import load

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = collect(load(release_dir()), tokens({"main": SENTENCES["main"]})["main"])
    args.file.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"{len(data['ids'])} tokens, {sum(data['durations'])} frames", file=sys.stderr)


if __name__ == "__main__":
    main()
