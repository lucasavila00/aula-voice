"""The predictor that samples: log F0, voicing and energy of a whole text from noise (Config.prosody "flow", issue #184).

The teacher does not say a text the same way twice. A loss on each frame gives the average of the ways, and the average of
sharp moves is a soft, early one. This network learns the way from noise to one contour (flow matching), so its output is one
of the ways. It reads the states of `Student.prosody_stack`, as the last layer `prosody_head` does.

The noise of a text is a function of its tokens only (`text_key`), so the same text gives the same contour on every run. One
noise for all texts does not work: it moves the start of every sentence in the same direction, by up to 2.4 semitones.
"""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .model import SEED, Attention, Stack, hash32, hash32_array, rotary_table
from .text import PAD

STEPS = 8
SHIFT = 2.0   # how much of the training is near the noise: `shift`
WIDTH, HEADS, INNER, KERNEL, BLOCKS = 128, 4, 384, 7, 4
WAVES = 32   # the cosines and sines of the time
CURVES = 3   # log F0, voicing, energy
FLOW_SEED = SEED + 2000003


def shift(u):
    """The time of the flow (0: noise, 1: the contour) at the place u of 0 to 1. The shape of a whole phrase shows through much
    noise, because it is in many frames, so the choice of the contour comes early, and more of the steps must be there."""
    return u / (u + SHIFT * (1 - u))


def grid(steps):
    """The times of the samples: `steps` + 1 from 0 to 1. They are close together at the start, where the shape of the phrase
    is chosen, and at the end, where its fast moves appear."""
    u = torch.linspace(0, 1, steps + 1)
    return (1 - (1 - u / (u + 3 * (1 - u))) ** 2).tolist()


def text_key(tokens, seed=0):
    """The 32-bit number of a text (a list of token ids): the sum of a hash32 of each place and its token. The pads do not
    count, so a row of a batch has the key that it has alone. `seed` gives another contour of the same text."""
    tokens = np.asarray(tokens, dtype=np.int64)
    place = np.flatnonzero(tokens != PAD)
    parts = hash32_array(place * 65536 + tokens[place])
    return int((int(parts.sum()) + FLOW_SEED + hash32(seed)) % 2 ** 32)


def noise(frames, key):
    """The start of the flow: normal numbers [frames, CURVES], by Box and Muller's formula from two hash32 values each."""
    index = np.arange(frames * CURVES, dtype=np.int64) * 2 + key
    first, second = ((hash32_array(index + i).astype(np.float64) + 0.5) / 2 ** 32 for i in (0, 1))
    value = np.sqrt(-2 * np.log(first)) * np.cos(2 * math.pi * second)
    return torch.from_numpy(value.reshape(frames, CURVES)).float()


class FlowBlock(nn.Module):
    """model.Block with a scale and a shift of its two inputs by the time."""

    def __init__(self, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(WIDTH, elementwise_affine=False)
        self.attention = Attention(WIDTH, HEADS, dropout)
        self.norm2 = nn.LayerNorm(WIDTH, elementwise_affine=False)
        self.depthwise = nn.Conv1d(WIDTH, WIDTH, KERNEL, padding=KERNEL // 2, groups=WIDTH)
        self.expand = nn.Linear(WIDTH, INNER)
        self.project = nn.Linear(INNER, WIDTH)
        self.time = nn.Parameter(torch.zeros(4, WIDTH))   # what this block adds to the shared scales and shifts
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask, table, time):
        keep = mask[..., None]
        scale1, shift1, scale2, shift2 = (time + self.time)[:, :, None].unbind(1)
        x = (x + self.dropout(self.attention(self.norm1(x) * (1 + scale1) + shift1, mask, table))) * keep
        y = (self.norm2(x) * (1 + scale2) + shift2) * keep
        y = self.depthwise(y.transpose(1, 2)).transpose(1, 2)
        return (x + self.dropout(self.project(self.dropout(F.gelu(self.expand(y)))))) * keep


class ProsodyFlow(nn.Module):
    def __init__(self, c):
        super().__init__()
        if c.prosody_reader != "voice":
            self.stack = Stack(c, c.prosody_layers)
        if c.prosody_reader == "encoder":
            self.encoder = Stack(c, c.encoder_layers)
        self.states = nn.Linear(c.channels, WIDTH)
        self.curves = nn.Linear(CURVES, WIDTH)
        self.time1, self.time2 = nn.Linear(2 * WAVES, WIDTH), nn.Linear(WIDTH, 4 * WIDTH)
        self.blocks = nn.ModuleList(FlowBlock(c.dropout) for _ in range(BLOCKS))
        self.norm = nn.LayerNorm(WIDTH)
        self.out = nn.Linear(WIDTH, CURVES)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        nn.init.zeros_(self.time2.weight)
        nn.init.zeros_(self.time2.bias)
        # The network works on (curve - mean) / scale: about -1 to 1 for each curve.
        self.register_buffer("mean", torch.tensor([0.0, 0.5, 0.0]))
        self.register_buffer("scale", torch.tensor([1.0, 0.5, 1.0]))

    def read(self, voice, frames, mask, tokens, durations, speakers):
        """What the network reads of a text (Config.prosody_reader). `frames` is the input of the voice's prosody_stack."""
        if voice.config.prosody_reader == "voice":
            return voice.prosody_stack(frames, mask)
        if voice.config.prosody_reader == "encoder":
            token_mask = durations > 0   # a token has at least one frame, the padding none
            hidden = (voice.tokens(tokens) + voice.voices(speakers)[:, None]) * token_mask[..., None]
            frames = voice.expand(self.encoder(hidden, token_mask), durations, token_mask, speakers)[0]
        return self.stack(frames, mask)

    def forward(self, x, states, time, mask):
        """The contour that the network expects at the end [B, T, CURVES], from the point x of the flow at `time` [B]."""
        angle = time[:, None] * 2 ** torch.linspace(0, 10, WAVES, device=x.device) * math.pi / 2
        wave = torch.cat((angle.cos(), angle.sin()), dim=-1)
        time = self.time2(F.silu(self.time1(wave))).view(-1, 4, WIDTH)
        table = rotary_table(x.shape[1], WIDTH // HEADS, x.device)
        y = (self.states(states) + self.curves(x)) * mask[..., None]
        for block in self.blocks:
            y = block(y, mask, table, time)
        return self.out(self.norm(y)) * mask[..., None]

    def sample(self, states, mask, keys, steps=STEPS):
        """One contour for each row, from the noise of its key, in the units of the labels. The voicing is a number: above 0 is voiced.

        The solver is DPM-Solver++ (2M): it calls the network once a step, and continues the line through its last two answers.
        With 8 calls the contour has the fast moves of 32 plain (Euler) steps."""
        x = torch.stack([noise(states.shape[1], key) for key in keys]).to(states) * mask[..., None]
        times, before = grid(steps), None
        for i, (now, then) in enumerate(zip(times[:-1], times[1:])):
            end = self(x, states, x.new_full((len(x),), now), mask)
            goal = end
            if i > 1 and then < 1:   # the first step has no place on the scale log(t / (1 - t)), and the last no length
                last, here, there = (math.log(t / (1 - t)) for t in (times[i - 1], now, then))
                goal = end + (there - here) / (2 * (here - last)) * (end - before)
            rest = (1 - then) / (1 - now)   # the part of the noise that stays
            x, before = rest * x + (then - rest * now) * goal, end
        pitch, voicing, energy = (x * self.scale + self.mean).unbind(-1)
        return torch.stack((pitch, 2 * voicing - 1, energy), dim=-1) * mask[..., None]
