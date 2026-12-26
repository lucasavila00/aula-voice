"""The critics and the losses that Vocos trains with (`aula_voice.train --vocos-recipe`). Training only.

They are those of https://github.com/gemelo-ai/vocos (MIT, Copyright (c) 2023 Charactr Inc.), with the names of its weights: the
period critics of HiFi-GAN (weight 1), the critics of the complex STFT in 5 bands of the Descript Audio Codec (weight SPECTRUM),
the hinge loss, the distance of the inner values of the critics, and the distance of the log mel spectrograms (weight MEL).

`load` gives critics that are trained: Vocos's own site has none, so they are those of a Vocos of the Barcelona Supercomputing
Center (Apache-2.0, 22,050 Hz, 1.8 million steps on LibriTTS-R, LJ Speech and Catalan speech)."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm

MEL, SPECTRUM = 45.0, 0.1
BETAS, WEIGHT_DECAY = (0.8, 0.9), 0.01
PERIODS, PERIOD_WIDTHS = (2, 3, 5, 7, 11), (32, 128, 512, 1024, 1024)
SIZES, SPECTRUM_WIDTH, BANDS = (2048, 1024, 512), 32, (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
REPOSITORY, REVISION = "BSC-LT/vocos-mel-22khz", "b4b331d85370cdd94c644b5d1922a27a0b219c15"
CHECKPOINT = "vocos_checkpoint_epoch=183_step=3690672_val_loss=3.8142.ckpt"


def through(layers, x):
    """(the output, the inner values of each layer but the first)"""
    inner = []
    for i, layer in enumerate(layers):
        x = F.leaky_relu(layer(x), 0.1)
        if i:
            inner.append(x)
    return x, inner


class PeriodCritic(nn.Module):
    def __init__(self, period):
        super().__init__()
        self.period = period
        self.convs = nn.ModuleList(
            weight_norm(nn.Conv2d(a, b, (5, 1), (3 if i < len(PERIOD_WIDTHS) - 1 else 1, 1), (2, 0)))
            for i, (a, b) in enumerate(zip((1, *PERIOD_WIDTHS[:-1]), PERIOD_WIDTHS)))
        self.conv_post = weight_norm(nn.Conv2d(PERIOD_WIDTHS[-1], 1, (3, 1), padding=(1, 0)))

    def forward(self, wave):
        """(the scores, the inner values) of `wave` [B, S]"""
        wave = F.pad(wave[:, None], (0, -wave.shape[-1] % self.period), mode="reflect")
        x, inner = through(self.convs, wave.view(len(wave), 1, -1, self.period))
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
    """[(the weight, the answers of the critics)] of the two kinds, for the waves [B, S]."""

    def __init__(self):
        super().__init__()
        self.periods = nn.ModuleList(PeriodCritic(period) for period in PERIODS)
        self.spectra = nn.ModuleList(SpectrumCritic(size) for size in SIZES)

    def forward(self, wave):
        return [(1.0, [critic(wave) for critic in self.periods]), (SPECTRUM, [critic(wave) for critic in self.spectra])]


def critic_loss(real, fake):
    return sum(weight * sum((1 - r.float()).clamp_min(0).mean() + (1 + f.float()).clamp_min(0).mean() for (r, _), (f, _) in zip(rs, fs)) / len(rs)
               for (weight, rs), (_, fs) in zip(real, fake))


def voice_loss(real, fake):
    """(the adversarial loss, the feature loss) of the voice"""
    adversarial = sum(weight * sum((1 - f.float()).clamp_min(0).mean() for f, _ in fs) / len(fs) for weight, fs in fake)
    features = sum(weight * sum((r.detach().float() - f.float()).abs().mean() for (_, ri), (_, fi) in zip(rs, fs) for r, f in zip(ri, fi)) / len(rs)
                   for (weight, rs), (_, fs) in zip(real, fake))
    return adversarial, features


def mel_filters(sample_rate, size, mels):
    """[mels, bins]: triangles on the HTK mel scale with a peak of 1, as torchaudio makes them."""
    top = 2595 * torch.log10(torch.tensor(1 + sample_rate / 2 / 700, dtype=torch.float64))
    points = 700 * (10 ** (torch.linspace(0, float(top), mels + 2, dtype=torch.float64) / 2595) - 1)
    bins = torch.linspace(0, sample_rate / 2, size // 2 + 1, dtype=torch.float64)
    rising = (bins[None] - points[:-2, None]) / (points[1:-1] - points[:-2])[:, None]
    falling = (points[2:, None] - bins[None]) / (points[2:] - points[1:-1])[:, None]
    return torch.minimum(rising, falling).clamp_min(0).float()


class MelLoss(nn.Module):
    """The mean distance of the log mel spectrograms (natural log): 100 mels, a window of 1,024, a hop of 256."""

    size, hop, mels = 1024, 256, 100

    def __init__(self, sample_rate):
        super().__init__()
        self.register_buffer("window", torch.hann_window(self.size), persistent=False)
        self.register_buffer("filters", mel_filters(sample_rate, self.size, self.mels), persistent=False)

    def mel(self, wave):
        spectrum = torch.stft(wave.float(), self.size, self.hop, window=self.window, center=True, pad_mode="reflect", return_complex=True)
        size = torch.view_as_real(spectrum).square().sum(-1).add(1e-12).sqrt()   # a silent bin has a gradient too
        return torch.log((self.filters @ size).clamp_min(1e-7))

    def forward(self, fake, real):
        with torch.autocast(device_type=fake.device.type, enabled=False):
            return (self.mel(fake) - self.mel(real)).abs().mean()


def load():
    """The trained critics, from Hugging Face's cache or its site."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(REPOSITORY, CHECKPOINT, revision=REVISION)
    # The file also names four classes of torchaudio and vocos in its settings: empty classes stand in for them.
    names = torch.serialization.get_unsafe_globals_in_checkpoint(path)
    empty = [(type("Empty", (dict,), {"__setstate__": lambda self, state: None}), name) for name in names]
    with torch.serialization.safe_globals(empty):
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["state_dict"]
    kinds = {"multiperioddisc.discriminators.": "periods.", "multiresddisc.discriminators.": "spectra."}
    model = Critics()
    model.load_state_dict({new + k.removeprefix(old): v for old, new in kinds.items() for k, v in state.items()
                           if k.startswith(old) and not k.endswith("spec_fn.window")})
    return model
