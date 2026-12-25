"""Vocos, a public model that makes a wave from a log mel spectrogram (issue #228): the last part of the head convnext-vocos.

The network is that of https://github.com/gemelo-ai/vocos (MIT, Copyright (c) 2023 Charactr Inc.). The weights are
https://huggingface.co/charactr/vocos-mel-24khz (MIT): 24 kHz, 100 mels, a window of 1,024 and a hop of 256."""

import torch
from torch import nn
from torch.nn import functional as F

REPOSITORY, REVISION = "charactr/vocos-mel-24khz", "0feb3fdd929bcd6649e0e7c5a688cf7dd012ef21"
SIZE, HOP, MELS, WIDTH, INNER, BLOCKS = 1024, 256, 100, 512, 1536, 8


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.dwconv = nn.Conv1d(WIDTH, WIDTH, 7, padding=3, groups=WIDTH)
        self.norm = nn.LayerNorm(WIDTH, eps=1e-6)
        self.pwconv1, self.pwconv2 = nn.Linear(WIDTH, INNER), nn.Linear(INNER, WIDTH)
        self.gamma = nn.Parameter(torch.ones(WIDTH))

    def forward(self, x):
        y = self.norm(self.dwconv(x.transpose(1, 2)).transpose(1, 2))
        return x + self.gamma * self.pwconv2(F.gelu(self.pwconv1(y)))


class Vocos(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Conv1d(MELS, WIDTH, 7, padding=3)
        self.norm = nn.LayerNorm(WIDTH, eps=1e-6)
        self.convnext = nn.ModuleList(Block() for _ in range(BLOCKS))
        self.final_layer_norm = nn.LayerNorm(WIDTH, eps=1e-6)
        self.out = nn.Linear(WIDTH, SIZE + 2)
        self.register_buffer("window", torch.hann_window(SIZE))
        self.register_buffer("filters", torch.zeros(SIZE // 2 + 1, MELS))

    def mel(self, wave):
        """The log mel spectrogram [B, MELS, T] of `wave` [B, samples]."""
        with torch.autocast(device_type=wave.device.type, enabled=False):
            spectrum = torch.stft(wave.float(), SIZE, HOP, window=self.window, center=True, pad_mode="reflect", return_complex=True)
            size = (spectrum.real.square() + spectrum.imag.square() + 1e-12).sqrt()   # a silent bin has a gradient too
            return torch.log((size.transpose(1, 2) @ self.filters).transpose(1, 2).clamp_min(1e-7))

    def decode(self, mel):
        x = self.norm(self.embed(mel).transpose(1, 2))
        for block in self.convnext:
            x = block(x)
        level, phase = self.out(self.final_layer_norm(x)).transpose(1, 2).float().chunk(2, dim=1)
        spectrum = torch.exp(level).clamp(max=1e2) * torch.complex(torch.cos(phase), torch.sin(phase))
        return torch.istft(spectrum, SIZE, HOP, window=self.window, center=True)

    def forward(self, wave):
        """`wave` [B, samples], made again from its mel."""
        length = wave.shape[1]
        return self.decode(self.mel(F.pad(wave, (0, -length % HOP + HOP))))[:, :length]


def load():
    """The public weights, from Hugging Face's cache or its site."""
    from huggingface_hub import hf_hub_download

    state = torch.load(hf_hub_download(REPOSITORY, "pytorch_model.bin", revision=REVISION), map_location="cpu", weights_only=True)
    names = {"feature_extractor.mel_spec.mel_scale.fb": "filters", "head.istft.window": "window"}
    own = {names.get(k, k.removeprefix("backbone.").removeprefix("head.")): v for k, v in state.items()
           if k != "feature_extractor.mel_spec.spectrogram.window"}
    model = Vocos()
    model.load_state_dict(own)
    return model
