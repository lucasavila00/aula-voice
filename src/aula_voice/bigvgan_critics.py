"""The critics that BigVGAN v2 trains with (`aula_voice.pretrain --sound-part`). A part of the pretraining.

They are those of https://github.com/NVIDIA/BigVGAN (MIT, Copyright (c) 2024 NVIDIA CORPORATION), with the names of its weights: the
period critics of HiFi-GAN (MIT, Copyright (c) 2020 Jungil Kong) and the critics of the constant-Q transform (CQT) at 3 sizes of
Amphion (MIT, Copyright (c) 2023 Amphion). The loss is the sum over the critics of the squared errors of the scores, and 2 times
the distance of the inner values. The transform is that of nnAudio (MIT, Copyright (c) 2018 Kin Wai Cheuk) at 48 kHz.

`load` gives critics that are trained (MIT, 5 million steps): those of nvidia/bigvgan_v2_24khz_100band_256x, or for a voice at 48 kHz those
of nvidia/bigvgan_v2_44khz_128band_512x. These hear the sound as if it was at 44.1 kHz: 8% lower. The period critics hear all of it, and
the critics of the CQT up to 18 kHz."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm

from .critics import PERIODS, PeriodCritic, distance

FEATURES = 2.0
SOURCES = {24000: ("nvidia/bigvgan_v2_24khz_100band_256x", "c329ede9e9bbc100ddf5c91e2330a61921262370"),
           48000: ("nvidia/bigvgan_v2_44khz_128band_512x", "95a9d1dcb12906c03edd938d77b9333d6ded7dfb")}
CHECKPOINT = "bigvgan_discriminator_optimizer.pt"
OCTAVES, WIDTH, DILATIONS = 9, 128, (1, 2, 4)
SIZES = ((512, 24, 256), (256, 36, 512), (256, 48, 512))   # (hop at twice the rate, bins in an octave, samples of a kernel at 24 kHz)


class Transform(nn.Module):
    """The complex constant-Q transform [B, 2, T, OCTAVES x bins], from low to high. Its filters are in the file of the critics."""

    def __init__(self, hop, bins, size):
        super().__init__()
        self.hop = hop
        self.register_buffer("lowpass_filter", torch.zeros(1, 1, 256))
        self.register_buffer("lenghts", torch.zeros(OCTAVES * bins))
        self.register_buffer("cqt_kernels_real", torch.zeros(bins, 1, size))
        self.register_buffer("cqt_kernels_imag", torch.zeros(bins, 1, size))

    def forward(self, x):
        side, parts = self.cqt_kernels_real.shape[-1] // 2, []
        for octave in range(OCTAVES):   # the highest first; each next one at half of the rate
            if octave:
                x = F.conv1d(x, self.lowpass_filter, stride=2, padding=(self.lowpass_filter.shape[-1] - 1) // 2)
            padded, hop = F.pad(x, (side, side)), self.hop >> octave
            parts.insert(0, torch.stack((F.conv1d(padded, self.cqt_kernels_real, stride=hop),
                                         -F.conv1d(padded, self.cqt_kernels_imag, stride=hop)), dim=1))
        return (torch.cat(parts, dim=2) * self.lenghts.sqrt()[:, None]).transpose(2, 3)


class Resample(nn.Module):
    """To twice the rate"""

    def __init__(self):
        super().__init__()
        self.register_buffer("kernel", torch.zeros(2, 1, 15))

    def forward(self, wave):
        return F.conv1d(F.pad(wave, (7, 8))[:, None], self.kernel).transpose(1, 2).flatten(1)[:, None, :2 * wave.shape[-1]]


class ConstantQCritic(nn.Module):
    def __init__(self, hop, bins, size):
        super().__init__()
        self.bins = bins
        self.resample, self.cqt_transform = Resample(), Transform(hop, bins, size)
        self.conv_pres = nn.ModuleList(nn.Conv2d(2, 2, (3, 9), padding=(1, 4)) for _ in range(OCTAVES))
        self.convs = nn.ModuleList([
            nn.Conv2d(2, WIDTH, (3, 9), padding=(1, 4)),
            *(weight_norm(nn.Conv2d(WIDTH, WIDTH, (3, 9), (1, 2), (d, 4), (d, 1))) for d in DILATIONS),
            weight_norm(nn.Conv2d(WIDTH, WIDTH, (3, 3), padding=(1, 1)))])
        self.conv_post = weight_norm(nn.Conv2d(WIDTH, 1, (3, 3), padding=(1, 1)))

    def forward(self, wave):
        """(the scores, the inner values) of `wave` [B, S]"""
        with torch.autocast(device_type=wave.device.type, enabled=False):
            z = self.cqt_transform(self.resample(wave.float()))
        x = torch.cat([layer(part) for layer, part in zip(self.conv_pres, z.split(self.bins, dim=-1))], dim=-1)
        inner = []
        for layer in self.convs:
            x = F.leaky_relu(layer(x), 0.1)
            inner.append(x)
        return self.conv_post(x), inner


class Critics(nn.Module):
    def __init__(self, sample_rate=24000):
        super().__init__()
        self.hear = nn.Identity()
        self.mpd = nn.ModuleList(PeriodCritic(period, first=True) for period in PERIODS)
        self.mrd = nn.ModuleList(ConstantQCritic(hop, bins, size * (sample_rate // 24000)) for hop, bins, size in SIZES)

    def each(self):
        for critic in (*self.mpd, *self.mrd):
            yield critic, 1.0

    @staticmethod
    def critic_loss(real, fake):
        return (1 - real[0].float()).square().mean() + fake[0].float().square().mean()

    @staticmethod
    def voice_loss(real, fake):
        """(the adversarial loss, the feature loss) of the voice"""
        return (1 - fake[0].float()).square().mean(), FEATURES * distance(real, fake)


def load(sample_rate=24000):
    """The trained critics, from Hugging Face's cache or its site. The file (1.4 GB) also has their optimizers: they stay on the disk."""
    from huggingface_hub import hf_hub_download

    repository, revision = SOURCES[sample_rate]
    path = hf_hub_download(repository, CHECKPOINT, revision=revision)
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    model = Critics(sample_rate)
    model.load_state_dict({f"{kind}.{name.removeprefix('discriminators.')}": value for kind in ("mpd", "mrd") for name, value in state[kind].items()})
    return model
