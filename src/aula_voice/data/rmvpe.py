"""RMVPE: a neural pitch tracker, as an option for the pitch and voicing labels (issue #33).

The network is RMVPE (Wei et al., 2023, https://arxiv.org/abs/2306.15412; code
https://github.com/Dream-High/RMVPE, Apache-2.0). This file is changed from the copy in RVC
(https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI, `infer/rmvpe.py`, MIT, see
NOTICE): the same layers and parameter names, so RVC's weights load unchanged; the mel spectrogram
with `torch.stft` only; fp32 only; a vectorized decode. The weights are RVC's `rmvpe.pt` (MIT),
pinned by URL and SHA-256 in pins.py and downloaded on first use.

RMVPE hears 16 kHz audio and gives one pitch every 10 ms. `Rmvpe.f0` resamples the 24 kHz clip
and reads the pitch at the centre of each student frame (sample t * hop + hop / 2, as pYIN in
prosody.py): between two voiced RMVPE frames it interpolates the pitch in cents; otherwise it takes
the nearer frame. A frame is voiced when the top salience is above `VOICING_THRESHOLD` and the pitch
is inside [f0_min, f0_max] (pYIN's range).
"""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..config import Config

SAMPLE_RATE = 16000
HOP = 160  # 10 ms
N_FFT = 1024
N_MELS = 128
MEL_FMIN, MEL_FMAX = 30.0, 8000.0
BINS = 360
# Bin k is 20 * k + CENTS_OFFSET cents above 10 Hz.
CENTS_OFFSET = 1997.3794084376191
# RVC's default threshold on the top salience.
VOICING_THRESHOLD = 0.03


# --- The network (RVC's layers and names) --------------------------------------------------------


class ConvBlockRes(nn.Module):
    def __init__(self, in_channels, out_channels, momentum=0.01):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, (3, 3), padding=(1, 1), bias=False),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, (3, 3), padding=(1, 1), bias=False),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(),
        )
        self.shortcut = nn.Conv2d(in_channels, out_channels, (1, 1)) if in_channels != out_channels else None

    def forward(self, x):
        return self.conv(x) + (x if self.shortcut is None else self.shortcut(x))


class ResEncoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, n_blocks=1, momentum=0.01):
        super().__init__()
        self.conv = nn.ModuleList([ConvBlockRes(in_channels, out_channels, momentum)])
        self.conv.extend(ConvBlockRes(out_channels, out_channels, momentum) for _ in range(n_blocks - 1))
        self.pool = nn.AvgPool2d(kernel_size=kernel_size) if kernel_size is not None else None

    def forward(self, x):
        for conv in self.conv:
            x = conv(x)
        return x if self.pool is None else (x, self.pool(x))


class Encoder(nn.Module):
    def __init__(self, in_channels, n_encoders, kernel_size, n_blocks, out_channels=16, momentum=0.01):
        super().__init__()
        self.bn = nn.BatchNorm2d(in_channels, momentum=momentum)
        self.layers = nn.ModuleList()
        for _ in range(n_encoders):
            self.layers.append(ResEncoderBlock(in_channels, out_channels, kernel_size, n_blocks, momentum))
            in_channels, out_channels = out_channels, out_channels * 2
        self.out_channel = out_channels

    def forward(self, x):
        skips = []
        x = self.bn(x)
        for layer in self.layers:
            skip, x = layer(x)
            skips.append(skip)
        return x, skips


class Intermediate(nn.Module):
    def __init__(self, in_channels, out_channels, n_inters, n_blocks, momentum=0.01):
        super().__init__()
        self.layers = nn.ModuleList([ResEncoderBlock(in_channels, out_channels, None, n_blocks, momentum)])
        self.layers.extend(
            ResEncoderBlock(out_channels, out_channels, None, n_blocks, momentum) for _ in range(n_inters - 1)
        )

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class ResDecoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride, n_blocks=1, momentum=0.01):
        super().__init__()
        out_padding = (0, 1) if stride == (1, 2) else (1, 1)
        self.conv1 = nn.Sequential(
            nn.ConvTranspose2d(
                in_channels, out_channels, (3, 3), stride=stride, padding=(1, 1), output_padding=out_padding,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(),
        )
        self.conv2 = nn.ModuleList([ConvBlockRes(out_channels * 2, out_channels, momentum)])
        self.conv2.extend(ConvBlockRes(out_channels, out_channels, momentum) for _ in range(n_blocks - 1))

    def forward(self, x, skip):
        x = torch.cat((self.conv1(x), skip), dim=1)
        for conv in self.conv2:
            x = conv(x)
        return x


class Decoder(nn.Module):
    def __init__(self, in_channels, n_decoders, stride, n_blocks, momentum=0.01):
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(n_decoders):
            self.layers.append(ResDecoderBlock(in_channels, in_channels // 2, stride, n_blocks, momentum))
            in_channels //= 2

    def forward(self, x, skips):
        for i, layer in enumerate(self.layers):
            x = layer(x, skips[-1 - i])
        return x


class DeepUnet(nn.Module):
    def __init__(self, kernel_size, n_blocks, en_de_layers=5, inter_layers=4, in_channels=1, en_out_channels=16):
        super().__init__()
        self.encoder = Encoder(in_channels, en_de_layers, kernel_size, n_blocks, en_out_channels)
        self.intermediate = Intermediate(
            self.encoder.out_channel // 2, self.encoder.out_channel, inter_layers, n_blocks
        )
        self.decoder = Decoder(self.encoder.out_channel, en_de_layers, kernel_size, n_blocks)

    def forward(self, x):
        x, skips = self.encoder(x)
        return self.decoder(self.intermediate(x), skips)


class BiGRU(nn.Module):
    def __init__(self, input_features, hidden_features, num_layers):
        super().__init__()
        self.gru = nn.GRU(input_features, hidden_features, num_layers=num_layers, batch_first=True, bidirectional=True)

    def forward(self, x):
        return self.gru(x)[0]


class E2E(nn.Module):
    """Log mel [B, n_mels, T] (T a multiple of 32) -> salience [B, T, 360] in [0, 1]."""

    def __init__(self, n_blocks=4, n_gru=1, kernel_size=(2, 2), en_de_layers=5, inter_layers=4, en_out_channels=16):
        super().__init__()
        self.unet = DeepUnet(kernel_size, n_blocks, en_de_layers, inter_layers, 1, en_out_channels)
        self.cnn = nn.Conv2d(en_out_channels, 3, (3, 3), padding=(1, 1))
        self.fc = nn.Sequential(BiGRU(3 * N_MELS, 256, n_gru), nn.Linear(512, BINS), nn.Dropout(0.25), nn.Sigmoid())

    def forward(self, mel):
        x = self.cnn(self.unet(mel.transpose(-1, -2).unsqueeze(1))).transpose(1, 2).flatten(-2)
        return self.fc(x)


# --- Decoding --------------------------------------------------------------------------------------


def salience_to_cents(salience: np.ndarray, threshold: float = VOICING_THRESHOLD) -> tuple[np.ndarray, np.ndarray]:
    """`[T, 360]` salience -> cents above 10 Hz `[T]` (the salience-weighted mean of the 9 bins
    around the top bin, as RVC) and voiced `[T]` (top salience above `threshold`)."""
    salience = np.asarray(salience, dtype=np.float64)
    top = salience.argmax(axis=1)
    padded = np.pad(salience, ((0, 0), (4, 4)))
    window = top[:, None] + np.arange(9)[None]  # bins top-4 .. top+4, in the padded salience
    weights = np.take_along_axis(padded, window, axis=1)
    cents = 20.0 * (window - 4) + CENTS_OFFSET
    total = weights.sum(axis=1)
    mean = (weights * cents).sum(axis=1) / np.maximum(total, 1e-12)
    voiced = salience.max(axis=1) > threshold
    return mean, voiced


def cents_to_hz(cents: np.ndarray) -> np.ndarray:
    return 10.0 * 2.0 ** (np.asarray(cents) / 1200.0)


def to_frames(cents: np.ndarray, voiced: np.ndarray, frames: int, config: Config = Config(), shift: float = 0.0):
    """The 10 ms track read at the centre of each student frame: `(f0 Hz [frames], voiced [frames])`.

    Frame t's centre is (t * hop + hop / 2) / sample_rate seconds; RMVPE frame j is at j * 10 ms.
    Between two voiced RMVPE frames the pitch is interpolated in cents; otherwise the nearer one
    is taken. Beyond the last RMVPE frame, the last one is taken. `shift` (seconds) moves the read
    points (for the comparison only). Any 10 ms track works, for example CREPE's.
    """
    c = config
    position = ((np.arange(frames) * c.hop + c.hop / 2) / c.sample_rate + shift) * SAMPLE_RATE / HOP
    last = len(cents) - 1
    position = np.maximum(position, 0.0)
    left = np.clip(np.floor(position).astype(np.int64), 0, last)
    right = np.clip(left + 1, 0, last)
    weight = np.clip(position - left, 0.0, 1.0)
    nearer = np.where(weight < 0.5, left, right)
    both = voiced[left] & voiced[right]
    f0_cents = np.where(both, cents[left] * (1 - weight) + cents[right] * weight, cents[nearer])
    out_voiced = np.where(both, True, voiced[nearer])
    f0 = cents_to_hz(f0_cents)
    out_voiced &= (f0 >= c.f0_min) & (f0 <= c.f0_max)
    return np.where(out_voiced, f0, np.nan), out_voiced


# --- The tracker -----------------------------------------------------------------------------------


class Rmvpe:
    """RMVPE on one device. `f0(wave, frames)` gives the pitch at the student's frames.

    The weights come from `weights` (a path) or are downloaded into `directory` (pins.py). For
    tests, pass a `model` (any module with E2E's input and output).
    """

    def __init__(self, directory: Path | None = None, device: str = "cuda", model: nn.Module | None = None,
                 config: Config = Config(), threshold: float = VOICING_THRESHOLD):
        import librosa

        self.device, self.config, self.threshold = torch.device(device), config, threshold
        if model is None:
            from . import pins

            path = pins.rmvpe_weights(Path(directory) if directory else Path("data/rmvpe"))
            model = E2E()
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.model = model.float().eval().to(self.device)
        basis = librosa.filters.mel(sr=SAMPLE_RATE, n_fft=N_FFT, n_mels=N_MELS, fmin=MEL_FMIN, fmax=MEL_FMAX, htk=True)
        self.mel_basis = torch.from_numpy(basis).float().to(self.device)
        self.window = torch.hann_window(N_FFT, device=self.device)

    def mel(self, audio16: torch.Tensor) -> torch.Tensor:
        """`[S]` 16 kHz audio -> log mel `[n_mels, S // HOP + 1]` (centred frames)."""
        spectrum = torch.stft(audio16, N_FFT, HOP, N_FFT, self.window, center=True, return_complex=True)
        return torch.log(torch.clamp(self.mel_basis @ spectrum.abs(), min=1e-5))

    @torch.no_grad()
    def salience(self, wave: np.ndarray) -> np.ndarray:
        """`[T, 360]` salience of a 24 kHz clip, one row every 10 ms."""
        import librosa

        audio16 = librosa.resample(np.asarray(wave, np.float32), orig_sr=self.config.sample_rate,
                                   target_sr=SAMPLE_RATE, res_type="soxr_hq")
        mel = self.mel(torch.from_numpy(np.ascontiguousarray(audio16)).to(self.device))
        length = mel.shape[-1]
        mel = nn.functional.pad(mel, (0, -length % 32))
        return self.model(mel[None])[0, :length].float().cpu().numpy()

    def f0(self, wave: np.ndarray, frames: int, shift: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        cents, voiced = salience_to_cents(self.salience(wave), self.threshold)
        return to_frames(cents, voiced, frames, self.config, shift)
