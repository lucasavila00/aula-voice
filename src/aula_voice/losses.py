"""Training losses and the waveform discriminators.

Copied from tiny-voca's src/tiny_voca/losses.py (https://github.com/n4ze3m/tiny-voca, Apache-2.0,
see NOTICE). Added: `FrameMel`, the target of the auxiliary mel head and the input of the head-only
fallback, on the student's frame grid, `NoiseRegion` and `MovementLoss`. The rest is unchanged.
"""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm

from .movement import DB, FLOOR, QUIET, bands, fast_movement


def masked_mean(value, mask):
    return (value * mask).sum() / mask.sum().clamp_min(1)


def magnitude(wave, fft, hop, window):
    spectrum = torch.stft(wave.float(), fft, hop, window=window, center=True, pad_mode="constant", return_complex=True)
    # sqrt(re^2 + im^2 + eps): finite gradient at exact zeros (padding, silence).
    return torch.view_as_real(spectrum).square().sum(-1).add(1e-9).sqrt()


def mel_filterbank(sample_rate, fft, n_mels):
    """Slaney-scale triangular filters with area normalisation, [n_mels, bins]."""
    step, knee, slope = 200.0 / 3, 1000.0, math.log(6.4) / 27

    def to_hz(mel):
        return torch.where(mel < knee / step, mel * step, knee * torch.exp((mel - knee / step) * slope))
    top = knee / step + math.log(sample_rate / 2 / knee) / slope if sample_rate / 2 > knee else sample_rate / 2 / step
    points = to_hz(torch.linspace(0, top, n_mels + 2, dtype=torch.float64))
    bins = torch.linspace(0, sample_rate / 2, fft // 2 + 1, dtype=torch.float64)
    rising = (bins[None] - points[:-2, None]) / (points[1:-1] - points[:-2])[:, None]
    falling = (points[2:, None] - bins[None]) / (points[2:] - points[1:-1])[:, None]
    weights = torch.minimum(rising, falling).clamp_min(0) * (2.0 / (points[2:] - points[:-2]))[:, None]
    return weights.float()


@dataclass
class NoiseRegion:
    """Where the student's audio is noise (Config.unvoiced_noise, Config.breath_noise): in each frame, the bins above
    its `limit` [B, T] in Hz (model.noise_limit; infinite in a voiced frame, below 0 in a breath). Noise never matches the exact bins of the target, so there the losses compare levels.
    An STFT frame has the limit of the frame that holds its centre."""

    limit: torch.Tensor
    hop: int
    sample_rate: int
    band: float = 1000.0   # Hz: the width of the mean of `levels`

    def inside(self, value, fft, hop):
        """True for the bins of `value` [B, bins, frames] in the region."""
        bins, count = value.shape[1:]
        frame = (torch.arange(count, device=self.limit.device) * hop // self.hop).clamp(max=self.limit.shape[1] - 1)
        frequency = torch.arange(bins, device=self.limit.device) * self.sample_rate / fft
        return frequency[None, :, None] > self.limit[:, None, frame]

    def levels(self, value, fft, hop):
        """Magnitudes [B, bins, frames] with each bin of the region replaced by its level: the root mean square
        over `band` Hz and one frame of the model (the head sets one level for each frame), from bins of the
        region only. All other bins stay as they are."""
        inside = self.inside(value, fft, hop)
        bins, frames = (2 * (int(size) // 2) for size in (self.band * fft / self.sample_rate, self.hop / hop))
        power, share = (F.avg_pool2d(x, (bins + 1, frames + 1), 1, (bins // 2, frames // 2), count_include_pad=False)
                        for x in (value.square() * inside, inside.to(value.dtype)))
        # The small term: a finite gradient outside the region, where the power is 0.
        level = (power / share.clamp_min(1e-3) + 1e-12).sqrt()
        return torch.where(inside, level, value)

    def exact(self, value, fft, hop):
        """1 for the bins of `value` [B, bins, frames] outside the region, 0 inside."""
        return (~self.inside(value, fft, hop)).float()


class SpectralLoss(nn.Module):
    """Multi-resolution STFT and log-mel distances over whole utterances.

    Frames whose centre lies beyond an utterance's length are masked, so padded
    batches give the same value as the utterances would alone. No parameters.
    With a NoiseRegion, the magnitudes in the region are smoothed levels in all the terms.
    """

    def __init__(self, sample_rate, resolutions=((512, 128), (1024, 256), (2048, 512)), mel=(1024, 256, 80)):
        super().__init__()
        # mel None: the STFT terms only (the short windows of train.py --short-windows); the mel distance is None.
        self.resolutions, self.mel = tuple(resolutions), None if mel is None else tuple(mel)
        for fft in {fft for fft, _ in self.resolutions} | ({self.mel[0]} if self.mel else set()):
            self.register_buffer(f"window_{fft}", torch.hann_window(fft), persistent=False)
        if self.mel:
            self.register_buffer("filters", mel_filterbank(sample_rate, self.mel[0], self.mel[2]), persistent=False)

    def log_mel(self, wave, noise=None):
        fft, hop, _ = self.mel
        value = magnitude(wave, fft, hop, getattr(self, f"window_{fft}"))
        value = value if noise is None else noise.levels(value, fft, hop)
        return torch.log((self.filters @ value).clamp_min(1e-5))

    def forward(self, predicted, target, lengths, noise=None):
        total = predicted.new_zeros((), dtype=torch.float32)
        for fft, hop in self.resolutions:
            window = getattr(self, f"window_{fft}")
            p, t = magnitude(predicted, fft, hop, window), magnitude(target, fft, hop, window)
            mask = (torch.arange(p.shape[-1], device=p.device)[None] * hop < lengths[:, None]).float()[:, None]
            energy = (t.square() * mask).sum((1, 2)).sqrt()
            if noise is not None:
                p, t = noise.levels(p, fft, hop), noise.levels(t, fft, hop)
            logarithmic = ((p.clamp_min(1e-5).log() - t.clamp_min(1e-5).log()).abs() * mask).sum() / (mask.sum() * p.shape[1]).clamp_min(1)
            # Spectral convergence per utterance; the floor keeps silent input finite.
            convergence = (((p - t).square() * mask).sum((1, 2)) + 1e-9).sqrt() / energy.clamp_min(1.0)
            total = total + logarithmic + convergence.mean()
        if self.mel is None:
            return total / len(self.resolutions), None
        hop = self.mel[1]
        p, t = self.log_mel(predicted, noise), self.log_mel(target, noise)
        mask = (torch.arange(p.shape[-1], device=p.device)[None] * hop < lengths[:, None]).float()[:, None]
        mel = ((p - t).abs() * mask).sum() / (mask.sum() * p.shape[1]).clamp_min(1)
        return total / len(self.resolutions), mel


class PhaseLoss(nn.Module):
    """A loss on the phase of the audio against the target (issue #90, arm 13). The magnitude losses
    above cannot see the phase.

    For each resolution, the STFT of each signal becomes unit phasors u = X / |X|. Two derivatives of
    the phase are compared, as phasors, so no unwrapping is needed:
    - the instantaneous frequency (IF): u[t] x conj(u[t-1]), the phase step from frame to frame;
    - the group delay (GD): u[f] x conj(u[f-1]), the phase step from bin to bin.
    For each pair, the distance is |step(predicted) - step(target)|^2 / 2: for unit phasors this is
    1 - cos(the difference of the two phase steps), 0 when equal, 2 when opposite, and about 1 for
    random phase. A small floor in the norm (`floor` x the loudest target bin) keeps the gradient finite
    where a bin is near zero; it is the same for both signals, so equal audio gives exactly 0. Each pair
    is weighted by the target magnitudes of its two bins (their geometric mean, to the power `power`),
    so silent bins (where the phase means nothing) do not count, and the quiet high harmonics count
    more than with the plain magnitude.
    Frames whose centre lies beyond an utterance's length are masked. Returns (IF, GD). No parameters.
    With a NoiseRegion, a pair with a bin in the region adds 0. It still counts in the total weight, so the
    other pairs keep their weight.
    """

    def __init__(self, resolutions=((512, 128), (1024, 256)), power=0.5, floor=1e-3):
        super().__init__()
        self.resolutions, self.power, self.floor = tuple(resolutions), power, floor
        for fft in {fft for fft, _ in self.resolutions}:
            self.register_buffer(f"window_{fft}", torch.hann_window(fft), persistent=False)

    def spectrum(self, wave, fft, hop):
        window = getattr(self, f"window_{fft}")
        return torch.stft(wave.float(), fft, hop, window=window, center=True, pad_mode="constant", return_complex=True)

    @staticmethod
    def distance(p, t, weight, keep):
        """The weighted mean of |p - t|^2 / 2: 1 - cos(angle(p) - angle(t)) for unit phasors. A pair with
        `keep` 0 adds 0."""
        return (torch.view_as_real(p - t).square().sum(-1) / 2 * weight * keep).sum() / weight.sum().clamp_min(1e-12)

    def forward(self, predicted, target, lengths, noise=None):
        frequency = predicted.new_zeros((), dtype=torch.float32)
        delay = predicted.new_zeros((), dtype=torch.float32)
        for fft, hop in self.resolutions:
            p, t = self.spectrum(predicted, fft, hop), self.spectrum(target, fft, hop)   # [B, bins, frames]
            mask = (torch.arange(p.shape[-1], device=p.device)[None] * hop < lengths[:, None]).float()[:, None]
            magnitude = t.abs()
            scale = (magnitude * mask).amax().clamp_min(1e-9)   # the weight does not depend on the level
            level = (magnitude / scale) * mask
            floor = (self.floor * scale) ** 2
            # Squares of the parts, not abs(): abs() of a complex 0 has no gradient.
            power = torch.view_as_real(p).square().sum(-1)
            up, ut = p / (power + floor).sqrt(), t / (magnitude.square() + floor).sqrt()
            exact = torch.ones_like(level) if noise is None else noise.exact(level, fft, hop)
            pair_time = (level[..., 1:] * level[..., :-1]).pow(self.power / 2)
            frequency = frequency + self.distance(up[..., 1:] * up[..., :-1].conj(), ut[..., 1:] * ut[..., :-1].conj(),
                                                  pair_time, exact[..., 1:] * exact[..., :-1])
            pair_bins = (level[:, 1:] * level[:, :-1]).pow(self.power / 2)
            delay = delay + self.distance(up[:, 1:] * up[:, :-1].conj(), ut[:, 1:] * ut[:, :-1].conj(), pair_bins,
                                          exact[:, 1:] * exact[:, :-1])
        return frequency / len(self.resolutions), delay / len(self.resolutions)


class MovementLoss(nn.Module):
    """The size of the fast movement of the spectral envelope against the target (`--movement-loss`).

    A frame-by-frame loss gives the average of the many ways to say a glide, and the average moves too little. So this
    loss does not compare the movement. It compares its size (aula_voice.movement, steps 1 to 3) in each voiced frame:
    |log(size) - log(goal)|. Too small and too large count the same.
    The goal is sqrt(size of the target ** 2 + more ** 2) (`--movement-more`, dB): a small movement of the target gets a
    much larger goal, a large one almost its own size.
    The two sizes come from the audio, with the window and the frames of the head. Returns (loss, ratio): the ratio is
    the root mean square size against that of the goal. No parameters."""

    def __init__(self, config, more=0.0):
        super().__init__()
        self.more = more
        self.hop, self.fft = config.hop, config.istft_fft
        self.register_buffer("window", torch.hann_window(self.fft), persistent=False)
        self.register_buffer("down", bands(config)[0], persistent=False)

    def size(self, wave, voiced):
        side = (self.fft - self.hop) // 2
        wave = F.pad(wave.float(), (side, voiced.shape[1] * self.hop - wave.shape[-1] + side))
        spectrum = torch.stft(wave, self.fft, self.hop, window=self.window, center=False, return_complex=True)
        power = torch.view_as_real(spectrum).square().sum(-1).transpose(1, 2)
        return fast_movement(DB * torch.log(power @ self.down + FLOOR), voiced)[2]

    def forward(self, predicted, target, voiced):
        with torch.autocast(predicted.device.type, enabled=False):
            p, t = self.size(predicted, voiced), torch.hypot(self.size(target, voiced), predicted.new_tensor(self.more).float())
            loss = masked_mean((p.clamp_min(QUIET).log() - t.clamp_min(QUIET).log()).abs(), voiced)
            ratio = (masked_mean(p.square(), voiced) / masked_mean(t.square(), voiced).clamp_min(1e-9)).sqrt()
        return loss, ratio.detach()


class FrameMel(nn.Module):
    """Log mel spectrogram on the student's frames: frame t is centred on sample t * hop + hop / 2,
    as the prosody labels (data/prosody.py). [B, frames, n_mels]. No parameters."""

    def __init__(self, sample_rate, hop, fft, n_mels):
        super().__init__()
        self.hop, self.fft = hop, fft
        self.register_buffer("window", torch.hann_window(fft), persistent=False)
        self.register_buffer("filters", mel_filterbank(sample_rate, fft, n_mels), persistent=False)

    def forward(self, wave, frames):
        side = (self.fft - self.hop) // 2
        wave = F.pad(wave.float(), (side, frames * self.hop - wave.shape[-1] + side))
        spectrum = torch.stft(wave, self.fft, self.hop, window=self.window, center=False, return_complex=True)
        power = torch.view_as_real(spectrum).square().sum(-1).add(1e-9).sqrt()
        return torch.log((self.filters @ power).clamp_min(1e-5)).transpose(1, 2)


class PeriodDiscriminator(nn.Module):
    def __init__(self, period, channels=(1, 32, 96, 192, 384)):
        super().__init__()
        self.period = period
        self.layers = nn.ModuleList(weight_norm(nn.Conv2d(a, b, (5, 1), (3, 1), (2, 0))) for a, b in zip(channels[:-1], channels[1:]))
        self.output = weight_norm(nn.Conv2d(channels[-1], 1, (3, 1), padding=(1, 0)))

    def forward(self, wave):
        wave = F.pad(wave, (0, (-wave.shape[-1]) % self.period))
        x = wave.reshape(wave.shape[0], 1, -1, self.period)
        features = []
        for layer in self.layers:
            x = F.leaky_relu(layer(x), 0.1)
            features.append(x)
        return self.output(x), features


class SpectrogramDiscriminator(nn.Module):
    def __init__(self, fft, hop, channels=32):
        super().__init__()
        self.fft, self.hop = fft, hop
        self.register_buffer("window", torch.hann_window(fft), persistent=False)
        self.layers = nn.ModuleList([
            weight_norm(nn.Conv2d(1, channels, (3, 9), padding=(1, 4))),
            weight_norm(nn.Conv2d(channels, channels, (3, 9), stride=(1, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(channels, channels, (3, 9), stride=(1, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(channels, channels, (3, 9), stride=(1, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(channels, channels, (3, 3), padding=(1, 1))),
        ])
        self.output = weight_norm(nn.Conv2d(channels, 1, (3, 3), padding=(1, 1)))

    def forward(self, wave):
        x = magnitude(wave, self.fft, self.hop, self.window).transpose(1, 2)[:, None]   # [B,1,frames,bins]
        features = []
        for layer in self.layers:
            x = F.leaky_relu(layer(x), 0.1)
            features.append(x)
        return self.output(x), features


class Discriminators(nn.Module):
    """Training-only waveform critics. Never included in an inference export."""

    def __init__(self, periods=(2, 3, 5, 7, 11), resolutions=((512, 128), (1024, 256), (2048, 512))):
        super().__init__()
        self.networks = nn.ModuleList([PeriodDiscriminator(p) for p in periods]
                                      + [SpectrogramDiscriminator(fft, hop) for fft, hop in resolutions])

    def forward(self, wave):
        return [network(wave) for network in self.networks]


class ProsodyCritic(nn.Module):
    """Training-only critic of pitch contours (issue #143, `--prosody-critic`): it reads the log pitch on the
    voiced frames and the voicing, with the frame states of the text as its condition, and says per frame whether
    the contour is a recorded one. A per-frame L1 loss averages a fast rise or fall over the times it may happen,
    into an early, slow glide; a critic punishes that glide. Its receptive field is about 0.8 s."""

    def __init__(self, channels, width=64, condition=32):
        super().__init__()
        self.condition = nn.Linear(channels, condition)
        sizes = [(2 + condition, width, 1)] + [(width, width, d) for d in (1, 2, 4, 8)]
        self.layers = nn.ModuleList(weight_norm(nn.Conv1d(a, b, 5, padding=2 * d, dilation=d)) for a, b, d in sizes)
        self.output = weight_norm(nn.Conv1d(width, 1, 3, padding=1))

    def forward(self, contour, frames, mask):
        """contour [B, T, 2] (scaled log pitch times voicing, voicing), frames [B, T, C], mask [B, T]."""
        keep = mask[:, None].to(contour.dtype)
        x = torch.cat((contour, self.condition(frames)), dim=-1).transpose(1, 2) * keep
        features = []
        for layer in self.layers:
            x = F.leaky_relu(layer(x), 0.1) * keep
            features.append(x)
        return [(self.output(x)[:, 0] * keep[:, 0], features)]


def discriminator_loss(real, fake):
    return sum((r-1).square().mean() + f.square().mean()
               for (r, _), (f, _) in zip(real, fake)) / len(real)


def generator_gan_loss(real, fake):
    adversarial = sum((f-1).square().mean() for f, _ in fake) / len(fake)
    matching = sum(F.l1_loss(f, r.detach())
                   for (_, rs), (_, fs) in zip(real, fake) for r, f in zip(rs, fs))
    matching = matching / sum(len(fs) for _, fs in fake)
    return adversarial, matching
