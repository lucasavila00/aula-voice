"""The predictors that sample. They make the numbers of a whole text from noise:

- ProsodyFlow: log F0, voicing and energy of each frame (Config.prosody "flow", issue #184), and the levels of the highs
  (Config.high_levels, aula_voice.levels);
- DurationFlow: the length of each token (Config.durations "flow", issue #224), and with it the pitch and the energy of the token
  (Config.plan).

The teacher does not say a text the same way twice. A loss on each frame gives the average of the ways, and the average of
sharp moves is a soft, early one. This network learns the way from noise to one contour (flow matching), so its output is one
of the ways. ProsodyFlow reads the states of `Student.prosody_stack`, as the last layer `prosody_head` does. DurationFlow reads
the states of the text encoder, as the predictor of the average does.

The noise of a text is a function of its tokens only (`text_key`), so the same text gives the same contour on every run. One
noise for all texts does not work: it moves the start of every sentence in the same direction, by up to 2.4 semitones.
"""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .levels import BANDS
from .model import SEED, Attention, hash32, hash32_array, rotary_table
from .text import PAD

STEPS = 8
SHIFT = 2.0   # how much of the training is near the noise: `shift`
WIDTH, HEADS, INNER, KERNEL, BLOCKS = 128, 4, 384, 7, 4
WAVES = 32   # the cosines and sines of the time
CURVES = 3   # log F0, voicing, energy
PLANNED = [0, 2]   # the curves that the plan has for each token (Config.plan): log F0 and energy
FLOW_SEED, DURATION_SEED, LEVEL_SEED, PLAN_SEED = SEED + 2000003, SEED + 3000017, 1000033, 2000029


def shift(u):
    """The time of the flow (0: noise, 1: the contour) at the place u of 0 to 1. The shape of a whole phrase shows through much
    noise, because it is in many frames, so the choice of the contour comes early, and more of the steps must be there."""
    return u / (u + SHIFT * (1 - u))


def grid(steps):
    """The times of the samples: `steps` + 1 from 0 to 1. They are close together at the start, where the shape of the phrase
    is chosen, and at the end, where its fast moves appear."""
    u = torch.linspace(0, 1, steps + 1)
    return (1 - (1 - u / (u + 3 * (1 - u))) ** 2).tolist()


def text_key(tokens, seed=0, start=FLOW_SEED):
    """The 32-bit number of a text (a list of token ids): the sum of a hash32 of each place and its token. The pads do not
    count, so a row of a batch has the key that it has alone. `seed` gives another contour of the same text. `start` is FLOW_SEED
    or DURATION_SEED, so the pitch and the lengths of a text have different noise."""
    tokens = np.asarray(tokens, dtype=np.int64)
    place = np.flatnonzero(tokens != PAD)
    parts = hash32_array(place * 65536 + tokens[place])
    return int((int(parts.sum()) + start + hash32(seed)) % 2 ** 32)


def noise(frames, key, curves=CURVES):
    """The start of the flow: normal numbers [frames, curves], by Box and Muller's formula from two hash32 values each."""
    index = np.arange(frames * curves, dtype=np.int64) * 2 + key
    first, second = ((hash32_array(index + i).astype(np.float64) + 0.5) / 2 ** 32 for i in (0, 1))
    value = np.sqrt(-2 * np.log(first)) * np.cos(2 * math.pi * second)
    return torch.from_numpy(value.reshape(frames, curves)).float()


def token_means(curves, durations):
    """The mean of each curve [B, T, C] over the frames of each token [B, N, C]: the plan of a recording."""
    total = F.pad(curves.double().cumsum(1), (0, 0, 1, 0))
    ends = durations.cumsum(1)
    first, last = (total.gather(1, at[..., None].expand(-1, -1, curves.shape[-1])) for at in (ends - durations, ends))
    return ((last - first) / durations.clamp_min(1)[..., None]).to(curves)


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
        keep = 1.0 if mask is None else mask[..., None]
        scale1, shift1, scale2, shift2 = (time + self.time)[:, :, None].unbind(1)
        x = (x + self.dropout(self.attention(self.norm1(x) * (1 + scale1) + shift1, mask, table))) * keep
        y = (self.norm2(x) * (1 + scale2) + shift2) * keep
        y = self.depthwise(y.transpose(1, 2)).transpose(1, 2)
        return (x + self.dropout(self.project(self.dropout(F.gelu(self.expand(y)))))) * keep


class Flow(nn.Module):
    """The network and its solver, for `first` + `more` numbers at each place of a text. The `more` numbers have the noise of the
    key + `seed`, so the noise of the first ones is that of a voice with only them. `inputs`: the numbers beside the states."""

    def __init__(self, c, first, more, seed, inputs=0):
        super().__init__()
        self.first, self.more, self.seed = first, more, seed
        curves = first + more
        self.states = nn.Linear(c.channels + inputs, WIDTH)
        self.curves = nn.Linear(curves, WIDTH)
        self.time1, self.time2 = nn.Linear(2 * WAVES, WIDTH), nn.Linear(WIDTH, 4 * WIDTH)
        self.blocks = nn.ModuleList(FlowBlock(c.dropout) for _ in range(BLOCKS))
        self.norm = nn.LayerNorm(WIDTH)
        self.out = nn.Linear(WIDTH, curves)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        nn.init.zeros_(self.time2.weight)
        nn.init.zeros_(self.time2.bias)
        # The network works on (curve - mean) / scale: about -1 to 1 for each curve.
        self.register_buffer("mean", torch.zeros(curves))
        self.register_buffer("scale", torch.ones(curves))

    def forward(self, x, states, time, mask):
        """The contour that the network expects at the end [B, T, curves], from the point x of the flow at `time` [B], or [1] for all rows."""
        angle = time[:, None] * 2 ** torch.linspace(0, 10, WAVES, device=x.device) * math.pi / 2
        wave = torch.cat((angle.cos(), angle.sin()), dim=-1)
        time = self.time2(F.silu(self.time1(wave))).view(-1, 4, WIDTH)
        table = rotary_table(x.shape[1], WIDTH // HEADS, x.device)
        keep = 1.0 if mask is None else mask[..., None]
        y = (self.states(states) + self.curves(x)) * keep
        for block in self.blocks:
            y = block(y, mask, table, time)
        return self.out(self.norm(y)) * keep

    def sample(self, states, mask, keys, steps=STEPS):
        """One contour for each row, from the noise of its key, in the units of the labels."""
        x = torch.stack([self.noise(states.shape[1], key) for key in keys]).to(states) * mask[..., None]
        return self.walk(x, states, mask, steps) * mask[..., None]

    def noise(self, places, key):
        first = noise(places, key, self.first)
        return torch.cat((first, noise(places, key + self.seed, self.more)), dim=-1) if self.more else first

    def walk(self, x, states, mask, steps=STEPS):
        """`sample` from the noise x. The ONNX graph calls it with no mask.

        The solver is DPM-Solver++ (2M): it calls the network once a step, and continues the line through its last two answers.
        With 8 calls the contour has the fast moves of 32 plain (Euler) steps."""
        times, before = grid(steps), None
        for i, (now, then) in enumerate(zip(times[:-1], times[1:])):
            end = self(x, states, x.new_full((1,), now), mask)
            goal = end
            if i > 1 and then < 1:   # the first step has no place on the scale log(t / (1 - t)), and the last no length
                last, here, there = (math.log(t / (1 - t)) for t in (times[i - 1], now, then))
                goal = end + (there - here) / (2 * (here - last)) * (end - before)
            rest = (1 - then) / (1 - now)   # the part of the noise that stays
            x, before = rest * x + (then - rest * now) * goal, end
        return x * self.scale + self.mean


class ProsodyFlow(Flow):
    """With Config.plan it draws the curves inside the plan: the pitch and the energy of the token of each frame are inputs."""

    def __init__(self, c):
        super().__init__(c, CURVES, BANDS * c.high_levels, LEVEL_SEED, inputs=len(PLANNED) * c.plan + (c.lively is not None))
        self.lively = c.lively   # Config.lively: the last number of each state

    def on_frames(self, plan, owner):
        """The plan [B, N, 2] as an input: that of the token `owner` [B, T] of each frame, in the units of the network."""
        plan = (plan - self.mean[PLANNED]) / self.scale[PLANNED]
        return plan.gather(1, owner[..., None].expand(-1, -1, len(PLANNED)))

    def walk(self, x, states, mask, steps=STEPS):
        """The voicing is a number: above 0 is voiced."""
        if self.lively is not None:
            states = torch.cat((states, torch.full_like(states[..., :1], self.lively)), dim=-1)
        pitch, voicing, *others = super().walk(x, states, mask, steps).split(1, dim=-1)
        return torch.cat((pitch, 2 * voicing - 1, *others), dim=-1)


class DurationFlow(Flow):
    """log(1 + frames) of each token, as the predictor of the average gives. A label is a whole number of frames; the training
    adds a random part of -0.5 to 0.5 to it, and `Student.predict_plan` rounds it off again. With Config.plan it also gives the
    mean log F0 and the mean energy of the frames of each token, so one noise decides the three."""

    def __init__(self, c):
        super().__init__(c, 1, len(PLANNED) * c.plan, PLAN_SEED)
