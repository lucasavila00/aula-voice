"""The critics and the losses that Vocos trains with (`aula_voice.pretrain --sound-part`). A part of the pretraining.

They are those of https://github.com/gemelo-ai/vocos (MIT, Copyright (c) 2023 Charactr Inc.), with the names of its weights: the
period critics of HiFi-GAN (weight 1), the critics of the complex STFT in 5 bands of the Descript Audio Codec (weight SPECTRUM),
the hinge loss, the distance of the inner values of the critics, and the distance of the log mel spectrograms (weight MEL).

`load` gives critics that are trained: Vocos's own site has none, so they are those of a Vocos of the Barcelona Supercomputing
Center (Apache-2.0, 22,050 Hz, 1.8 million steps on LibriTTS-R, LJ Speech and Catalan speech). They hear a voice at 48 kHz cut to
24 kHz, the sound that they know. The critics of BigVGAN and the mel loss hear all of it."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm

from .rate import half_rate

MEL, SPECTRUM = 45.0, 0.1
BETAS, WEIGHT_DECAY = (0.8, 0.9), 0.01
PERIODS, PERIOD_WIDTHS = (2, 3, 5, 7, 11), (32, 128, 512, 1024, 1024)
SIZES, SPECTRUM_WIDTH, BANDS = (2048, 1024, 512), 32, (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
REPOSITORY, REVISION = "BSC-LT/vocos-mel-22khz", "b4b331d85370cdd94c644b5d1922a27a0b219c15"
CHECKPOINT = "vocos_checkpoint_epoch=183_step=3690672_val_loss=3.8142.ckpt"


def through(layers, x, first=False):
    """(the output, the inner values of each layer; without `first`, not of the first layer)"""
    inner = []
    for i, layer in enumerate(layers):
        x = F.leaky_relu(layer(x), 0.1)
        if i or first:
            inner.append(x)
    return x, inner


class PeriodCritic(nn.Module):
    def __init__(self, period, first=False):
        super().__init__()
        self.period, self.first = period, first   # `first`: the inner values of the first layer count too
        self.convs = nn.ModuleList(
            weight_norm(nn.Conv2d(a, b, (5, 1), (3 if i < len(PERIOD_WIDTHS) - 1 else 1, 1), (2, 0)))
            for i, (a, b) in enumerate(zip((1, *PERIOD_WIDTHS[:-1]), PERIOD_WIDTHS)))
        self.conv_post = weight_norm(nn.Conv2d(PERIOD_WIDTHS[-1], 1, (3, 1), padding=(1, 0)))

    def forward(self, wave):
        """(the scores, the inner values) of `wave` [B, S]"""
        wave = F.pad(wave[:, None], (0, -wave.shape[-1] % self.period), mode="reflect")
        x, inner = through(self.convs, wave.view(len(wave), 1, -1, self.period), self.first)
        x = self.conv_post(x)
        return x, [*inner, x]


class SpectrumCritic(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size
        self.register_buffer("window", torch.hann_window(size), persistent=False)
        edges = [int(band * (size // 2 + 1)) for band in BANDS]
        self.bands = list(zip(edges[:-1], edges[1:]))
        w = SPECTRUM_WIDTH
        shapes = ((2, (3, 9), 1), (w, (3, 9), 2), (w, (3, 9), 2), (w, (3, 9), 2), (w, (3, 3), 1))
        self.band_convs = nn.ModuleList(
            nn.ModuleList(weight_norm(nn.Conv2d(a, w, kernel, (1, step), (1, kernel[1] // 2))) for a, kernel, step in shapes)
            for _ in self.bands)
        self.conv_post = weight_norm(nn.Conv2d(w, 1, (3, 3), padding=(1, 1)))

    def forward(self, wave):
        with torch.autocast(device_type=wave.device.type, enabled=False):
            wave = wave.float()
            wave = wave - wave.mean(-1, keepdim=True)
            wave = 0.8 * wave / (wave.abs().amax(-1, keepdim=True) + 1e-9)
            spectrum = torch.stft(wave, self.size, self.size // 4, window=self.window, center=True, pad_mode="reflect", return_complex=True)
            spectrum = torch.view_as_real(spectrum).permute(0, 3, 2, 1)   # [B, 2, frames, bins]
        parts, inner = [], []
        for (low, high), layers in zip(self.bands, self.band_convs):
            x, values = through(layers, spectrum[..., low:high])
            parts.append(x)
            inner += values
        x = self.conv_post(torch.cat(parts, dim=-1))
        return x, [*inner, x]


class Critics(nn.Module):
    def __init__(self, sample_rate=24000):
        super().__init__()
        self.hear = half_rate if sample_rate == 48000 else nn.Identity()   # what a critic gets of the sound
        self.periods = nn.ModuleList(PeriodCritic(period) for period in PERIODS)
        self.spectra = nn.ModuleList(SpectrumCritic(size) for size in SIZES)

    def each(self):
        """(a critic, its weight). The loss of the set is the sum over its critics."""
        for weight, critics in ((1.0, self.periods), (SPECTRUM, self.spectra)):
            for critic in critics:
                yield critic, weight / len(critics)

    @staticmethod
    def critic_loss(real, fake):
        return (1 - real[0].float()).clamp_min(0).mean() + (1 + fake[0].float()).clamp_min(0).mean()

    @staticmethod
    def voice_loss(real, fake):
        """(the adversarial loss, the feature loss) of the voice"""
        return (1 - fake[0].float()).clamp_min(0).mean(), distance(real, fake)


class Weighted(nn.Module):
    """Sets of critics with a weight for what each set says to the voice. Each set keeps its own form of the losses."""

    def __init__(self, sets, weights):
        super().__init__()
        self.sets, self.weights = nn.ModuleList(sets), tuple(weights)

    def each(self):
        """(a critic, its weight for itself, its weight for the voice, the set with its losses)"""
        for critics, push in zip(self.sets, self.weights, strict=True):
            for critic, weight in critics.each():
                yield critic, weight, push * weight, critics


def distance(real, fake):
    """The distance of the inner values of a critic"""
    return sum((r.detach().float() - f.float()).abs().mean() for r, f in zip(real[1], fake[1]))


def teach_critics(critics, real, fake, autocast, scale):
    """The backward pass of the critics' losses, one critic at a time: all of them do not fit in 8 GB at once. -> the loss"""
    total = 0.0
    for critic, weight, _, losses in critics.each():
        with autocast():
            loss = weight * losses.critic_loss(critic(losses.hear(real)), critic(losses.hear(fake.detach())))
        scale(loss).backward()
        total = total + loss.detach()
    return total


def advise(critics, real, fake, autocast, scale):
    """What the critics say to the voice, one critic at a time. -> (the adversarial loss, the feature loss, their scaled gradient at `fake`)"""
    heard, adversarial, features = fake.detach().float().requires_grad_(True), 0.0, 0.0
    critics.requires_grad_(False)
    for critic, _, weight, losses in critics.each():
        with autocast():
            with torch.no_grad():
                answer = critic(losses.hear(real))
            a, f = losses.voice_loss(answer, critic(losses.hear(heard)))
        scale(weight * (a + f)).backward()
        adversarial, features = adversarial + weight * a.detach(), features + weight * f.detach()
    critics.requires_grad_(True)
    return adversarial, features, heard.grad


def judge(critics, real, fake, autocast, teach_scale, scale):
    """`teach_critics` and `advise` for a `real` that is not the same sound as `fake`, so without the feature loss. -> (the critics' loss, their
    scaled gradient at `fake`)"""
    lesson = teach_critics(critics, real, fake, autocast, teach_scale)
    heard = fake.detach().float().requires_grad_(True)
    critics.requires_grad_(False)
    for critic, _, weight, losses in critics.each():
        with autocast():
            answer = critic(losses.hear(heard))
            said = losses.voice_loss((answer[0], []), (answer[0], []))[0]
        scale(weight * said).backward()
    critics.requires_grad_(True)
    return lesson, heard.grad


def mel_filters(sample_rate, size, mels):
    """[mels, bins]: triangles on the HTK mel scale with a peak of 1, as torchaudio makes them."""
    top = 2595 * torch.log10(torch.tensor(1 + sample_rate / 2 / 700, dtype=torch.float64))
    points = 700 * (10 ** (torch.linspace(0, float(top), mels + 2, dtype=torch.float64) / 2595) - 1)
    bins = torch.linspace(0, sample_rate / 2, size // 2 + 1, dtype=torch.float64)
    rising = (bins[None] - points[:-2, None]) / (points[1:-1] - points[:-2])[:, None]
    falling = (points[2:, None] - bins[None]) / (points[2:] - points[1:-1])[:, None]
    return torch.minimum(rising, falling).clamp_min(0).float()


class MelLoss(nn.Module):
    """The mean distance of the log mel spectrograms (natural log): 100 mels, a window of 1,024, a hop of 256.
    At 48 kHz the window and the hop have the same time, and 123 mels up to 24 kHz are as wide as those 100 up to 12 kHz."""

    def __init__(self, sample_rate):
        super().__init__()
        self.size, self.hop, self.mels = (2048, 512, 123) if sample_rate == 48000 else (1024, 256, 100)
        self.register_buffer("window", torch.hann_window(self.size), persistent=False)
        self.register_buffer("filters", mel_filters(sample_rate, self.size, self.mels), persistent=False)

    def mel(self, wave):
        spectrum = torch.stft(wave.float(), self.size, self.hop, window=self.window, center=True, pad_mode="reflect", return_complex=True)
        size = torch.view_as_real(spectrum).square().sum(-1).add(1e-12).sqrt()   # a silent bin has a gradient too
        return torch.log((self.filters @ size).clamp_min(1e-7))

    def forward(self, fake, real):
        with torch.autocast(device_type=fake.device.type, enabled=False):
            return (self.mel(fake) - self.mel(real)).abs().mean()


def load(sample_rate=24000):
    """The trained critics, from Hugging Face's cache or its site."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(REPOSITORY, CHECKPOINT, revision=REVISION)
    # The file also names four classes of torchaudio and vocos in its settings: empty classes stand in for them.
    names = torch.serialization.get_unsafe_globals_in_checkpoint(path)
    empty = [(type("Empty", (dict,), {"__setstate__": lambda self, state: None}), name) for name in names]
    with torch.serialization.safe_globals(empty):
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["state_dict"]
    kinds = {"multiperioddisc.discriminators.": "periods.", "multiresddisc.discriminators.": "spectra."}
    model = Critics(sample_rate)
    model.load_state_dict({new + k.removeprefix(old): v for old, new in kinds.items() for k, v in state.items()
                           if k.startswith(old) and not k.endswith("spec_fn.window")})
    return model
