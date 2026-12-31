"""The holes of the highs: how deep they are, and what makes the sound part give them (`aula_voice.pretrain --own-curves`). A part of the pretraining.

The spectrogram of the teacher's vowels has small dark spots, "holes", above 4 kHz. Nothing tells the voice where a hole is, so a loss that compares
point by point has a safe answer: the average, an even haze. The losses here compare how deep the holes are, not where they are.

The voice speaks with its own curves (the pitch, the voicing, the energy and the levels of the highs), and the sound part must give the holes there too.
So a step has a second pass on them (`aula_voice.own_curves` makes the file). The recording has other curves, so in that pass nothing compares point by point.

| Loss | What it does |
| --- | --- |
| A critic of the holes (`HoleCritic`) | It tells the holes of the recording from those of the voice |
| The mean depth (`Goals.depth`) | From 5 to 9 kHz it goes to that of the recording |
| The power of each 1,000 Hz, over 0.11 s (`near_power`) | It goes to its goal. A deeper hole must not make the sound louder or quieter |
| The mean power of each 1,000 Hz (`Goals.level`) | It goes to its goal |

The goal of the power is that of the recording. On the voice's own curves it is what their levels ask for, from 5 kHz.
"""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm

from .levels import BIN_HZ, FLOOR, LOW, MEAN, SCALE, groups

DECIBELS = 4.343            # a neper of power
PATCH = (1200, 0.12)        # Hz, seconds: a hole is dark beside this much around it
QUIET = 1e-9                # far below the quietest speech: silence has no holes
FULL = 7.5                  # dB: about the depth of the teacher's holes
DEEPER = 0.12               # dB: the goal is this much over the depth of the recording, as the pull stops a little before its goal
CRITIC, DEPTH, POWER, LEVEL = 0.3, 20.0, 20.0, 4.0   # the weights. That of the critic is a part of the push of the mel loss
WARM = 200                  # the steps in which the push of a new critic grows from 0


def powers(wave, size, hop, window):
    """[B, bins, places]: the power of each point of the spectrogram, over that of the window."""
    spectrum = torch.stft(wave.float(), size, hop, window=window, center=True, pad_mode="reflect", return_complex=True)
    return torch.view_as_real(spectrum).square().sum(-1) / window.square().sum()


def around(x, width, size, hop, rate):
    """The mean of `x` over the patch around each point. A level of `x` is `width` bins wide."""
    patch = [2 * (round(n) // 2) + 1 for n in (PATCH[0] * size / rate / width, PATCH[1] * rate / hop)]
    return F.avg_pool2d(x, patch, 1, [n // 2 for n in patch], count_include_pad=False)


def places_of(voiced, count):
    """1 at the places of a spectrogram that are fully in the voiced sounds. `voiced` [B, S] is 1 or 0 at each sample."""
    return (F.interpolate(voiced[:, None], size=count, mode="linear")[:, :, None] > 0.99).float()


class Depth(nn.Module):
    """How deep the holes are: the spread of the log levels in the patch around each point.

    Each view has a window and a step in samples at 48 kHz, and the width in bins of one level. A long view sees the holes, and a short one also the dark
    between two pulses."""

    VIEWS = ((1024, 256, 4), (512, 128, 4))
    LOW, HIGH, NEAR = 4000, 20000, (5000, 9000)   # Hz. The ear hears a haze most in NEAR

    def __init__(self, sample_rate):
        super().__init__()
        self.rate = sample_rate
        for size, _, _ in self.VIEWS:
            self.register_buffer(f"window_{size}", torch.hann_window(size), persistent=False)

    def forward(self, wave, size, hop, width):
        power = powers(wave, size, hop, getattr(self, f"window_{size}"))[:, round(self.LOW * size / self.rate):round(self.HIGH * size / self.rate)]
        level = torch.log(F.avg_pool2d(power[:, None], (width, 1)) + QUIET)
        off = level - around(level, width, size, hop, self.rate)
        return (around(off.square(), width, size, hop, self.rate) + 1e-4).sqrt()

    def apart(self, fake, real, voiced):
        """How much deeper the holes of `fake` are than those of `real` and DEEPER, in nepers: for each view, the bands from 5 to 9 kHz."""
        out = []
        for size, hop, width in self.VIEWS:
            a, b = self(fake, size, hop, width), self(real, size, hop, width)
            on = places_of(voiced, a.shape[-1])
            low, high = (round((hz - self.LOW) * size / self.rate / width) for hz in self.NEAR)
            out.append((((a - b - DEEPER / DECIBELS) * on).sum((0, 1, 3)) / on.sum().clamp_min(1))[low:high])
        return out


class HoleCritic(nn.Module):
    """A critic that hears only the holes, from 4 to 12 kHz of the voiced sounds. It gets the log level of each point less the mean of the patch around it,
    so it knows nothing of the loudness or the colour of the sound. The critics of Vocos and BigVGAN do not hear the holes: when these are 1.5 dB deeper
    than the teacher's, what they say changes by 0.2%.

    It gives no distance of inner values: that compares point by point."""

    VIEWS, LOW, HIGH, WIDTH = ((1024, 256), (512, 128), (256, 64)), 4000, 12000, 48

    def __init__(self, sample_rate):
        super().__init__()
        self.rate, w = sample_rate, self.WIDTH
        for size, _ in self.VIEWS:
            self.register_buffer(f"window_{size}", torch.hann_window(size), persistent=False)
        shapes = ((1, w, (1, 1)), (w, w, (2, 1)), (w, 2 * w, (2, 2)), (2 * w, 2 * w, (1, 1)))
        self.views = nn.ModuleList(nn.ModuleList([*(weight_norm(nn.Conv2d(a, b, (5, 5), s, 2)) for a, b, s in shapes),
                                                  weight_norm(nn.Conv2d(2 * w, 1, (3, 3), 1, 1))]) for _ in self.VIEWS)

    def picture(self, wave, size, hop):
        power = powers(wave, size, hop, getattr(self, f"window_{size}"))
        level = torch.log(power[:, None, round(self.LOW * size / self.rate):round(self.HIGH * size / self.rate)] + QUIET)
        return (level - around(level, 1, size, hop, self.rate)) / 2

    def forward(self, wave, voiced, contrast=1.0):
        """[(the scores of a view, 1 where they count)]. `contrast`: the picture has holes that many times as deep."""
        out = []
        for (size, hop), layers in zip(self.VIEWS, self.views):
            with torch.autocast(device_type=wave.device.type, enabled=False):
                x = self.picture(wave, size, hop) * contrast
            for layer in layers[:-1]:
                x = F.leaky_relu(layer(x), 0.1)
            x = layers[-1](x).float()
            out.append((x, places_of(voiced, x.shape[-1]).expand_as(x)))
        return out

    @staticmethod
    def mean(parts, score):
        return sum((score(x) * on).sum() / on.sum().clamp_min(1) for x, on in parts) / len(parts)


def frame_power(wave, frames, sample_rate):
    """[B, frames, 20]: the mean power of each 1,000 Hz up to 20 kHz in each frame, with the windows of levels.high_levels."""
    window = sample_rate // BIN_HZ
    pieces = F.pad(wave.float(), (window // 4, window)).unfold(1, window, window // 2)[:, :frames] * torch.hann_window(window, device=wave.device)
    return torch.view_as_real(torch.fft.rfft(pieces)).square().sum(-1)[..., :500].unflatten(-1, (20, 25)).mean(-1)


def asked_power(levels, sample_rate):
    """[B, frames, 15]: the power from 5 to 20 kHz that the levels of the highs ask for, as frame_power gives it."""
    _, bins, bands = LOW
    power = (torch.exp(levels.float() * SCALE + MEAN) - FLOOR).clamp_min(0) * (sample_rate / 24000) ** 2
    return torch.cat((power[..., :bands].unflatten(-1, (-1, groups(sample_rate)[1][1] // bins)).mean(-1), power[..., bands:]), dim=-1)


def near_power(power, goal, on):
    """The distance of the power of each band over 9 frames (0.11 s) of the frames `on` [B, frames]. It is the log of the mean power, not the mean of the
    log: a deeper hole at the same power costs nothing. Half of the weight is even, and half goes with the power, so the few loud places count too."""
    def soft(x):
        return F.avg_pool1d((x * on[..., None]).transpose(1, 2), 9, 1, 4) / F.avg_pool1d(on[:, None], 9, 1, 4).clamp_min(0.1)
    a, b, on = soft(power), soft(goal), on[:, None]
    weight = on * (0.5 / on.sum().clamp_min(1) + 0.5 * b / (b * on).sum((0, 2), keepdim=True).clamp_min(1e-9))
    return ((torch.log(a + 1e-5) - torch.log(b + 1e-5)).abs() * weight).sum((0, 2)).mean()


def mean_power(power, on):
    """[bands]: the mean over the frames `on`."""
    return (power * on[..., None]).sum((0, 1)) / on.sum()


class Goals:
    """The losses that pull a mean to its goal, and the critic of the holes. A step has few clips, and its mean is off by chance, so a running mean says
    which way to go and how hard. `name`: the pass, and the start of the names of its metrics."""

    def __init__(self, sample_rate, learning_rate, betas, device):
        self.distance = Depth(sample_rate).to(device)
        self.critic = HoleCritic(sample_rate).to(device)
        self.optimizer = torch.optim.AdamW(self.critic.parameters(), lr=learning_rate, betas=betas, weight_decay=0.01)
        self.apart, self.power, self.warm = {}, {}, WARM

    def state(self):
        return {"hole_critic": self.critic.state_dict(), "hole_optimizer": self.optimizer.state_dict(), "hole_apart": self.apart, "hole_power": self.power,
                "hole_warm": self.warm}

    def start_from(self, state):
        """The critic of another training, if it has one."""
        if "hole_critic" in state:
            self.critic.load_state_dict(state["hole_critic"])
            self.warm = 1

    def load(self, state):
        self.critic.load_state_dict(state["hole_critic"])
        self.optimizer.load_state_dict(state["hole_optimizer"])
        self.apart, self.power, self.warm = dict(state["hole_apart"]), dict(state["hole_power"]), state["hole_warm"]

    def depth(self, fake, real, voiced, metrics, name):
        """The loss of the mean depth. The running mean is over about 20 steps, and the loss has all of its weight from 0.09 dB on."""
        apart = self.distance.apart(fake, real, voiced)
        count, before = self.apart.get(name, (0, [torch.zeros_like(x) for x in apart]))
        means = [m.to(x).lerp(x.detach(), max(0.05, 1 / (count + 1))) for m, x in zip(before, apart)]
        self.apart[name] = count + 1, means
        for view, m in zip(("long", "short"), means):
            metrics[f"{name}{view}_dB"] = m.mean() * DECIBELS + DEEPER
        return sum((x * (m / 0.02).clamp(-1, 1)).mean() for x, m in zip(apart, means)) / len(means)

    def level(self, power, goal, metrics, name, first=0):
        """The loss of the mean power [20] of each 1,000 Hz from `first` kHz. The level follows a push at once, so a hard push makes it swing. The running mean
        is over about 10 steps, and the loss has all of its weight from 0.87 dB on. A slow sum of the error takes what the other losses hold back."""
        count, before = self.power.get(name, (0, torch.zeros(3, len(power))))
        before = before.to(power)
        now = before[:2].lerp(torch.stack((power, goal)).detach(), max(0.1, 1 / (count + 1)))
        off = torch.log(now[0] / now[1].clamp_min(1e-9))
        held = (before[2] + 0.02 * off / 0.2).clamp(-1, 1)
        self.power[name] = count + 1, torch.cat((now, held[None]))
        for low, high in ((3, 5), (5, 7), (7, 9), (9, 12), (12, 20)):
            if low >= first:
                metrics[f"{name}{low}_{high}k_dB"] = off[low:high].mean() * DECIBELS
        return (torch.log(power + 1e-9) * (held + off / 0.2).clamp(-1, 1))[first:].mean()

    def push(self, fake, real, voiced, metrics, name, size, step):
        """One step of the critic, then its gradient at `fake`: CRITIC times `size`, the size of the push of the mel loss."""
        critic = self.critic
        self.optimizer.zero_grad(set_to_none=True)
        told = critic(real, voiced, 1 + DEEPER / FULL), critic(fake.detach(), voiced)
        lesson = critic.mean(told[0], lambda x: (1 - x).square()) + critic.mean(told[1], torch.square)
        lesson.backward()
        nn.utils.clip_grad_norm_(critic.parameters(), 10)
        self.optimizer.step()
        heard = fake.detach().float().requires_grad_(True)
        critic.requires_grad_(False)
        answer = critic.mean(critic(heard, voiced), lambda x: (1 - x).square())
        push = torch.autograd.grad(answer, heard)[0]
        critic.requires_grad_(True)
        metrics[f"{name}hole_critic"], metrics[f"{name}hole_answer"] = lesson, answer
        return torch.nan_to_num(push * (CRITIC * min(1.0, step / self.warm) * size / push.norm().clamp_min(1e-12)))
