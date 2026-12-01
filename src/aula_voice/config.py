"""Settings of the student model. See docs/model.md."""

from dataclasses import asdict, dataclass

from .text import VOCAB_SIZE


@dataclass(frozen=True)
class Config:
    # Audio: Kokoro's rate. One Kokoro duration frame (600 samples) is two student frames.
    sample_rate: int = 24000
    hop: int = 300
    n_fft: int = 1200
    n_mels: int = 80
    f0_min: float = 50.0
    f0_max: float = 600.0
    pitch_reference_hz: float = 200.0
    speakers: tuple[str, ...] = ("bf_emma",)
    vocab_size: int = VOCAB_SIZE
    # tiny-voca's body (192 channels).
    channels: int = 192
    heads: int = 4
    feedforward: int = 640
    kernel: int = 7
    encoder_layers: int = 4
    prosody_layers: int = 2
    acoustic_layers: int = 5
    dropout: float = 0.1
    predictor_channels: int = 128
    # The head: ConvNeXt blocks, then magnitude and phase, then an inverse STFT.
    head_channels: int = 256
    head_inner: int = 768
    head_blocks: int = 8
    head_kernel: int = 7
    max_tokens: int = 512
    max_frames: int = 6000
    energy_mean: float = -4.0
    energy_scale: float = 2.0

    def __post_init__(self):
        if self.n_fft != 4 * self.hop:
            raise ValueError("the inverse STFT overlap-add assumes a window of four hops")
        if self.channels % self.heads or (self.channels // self.heads) % 2:
            raise ValueError("channels must be divisible by heads with an even head width")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        return cls(**{**value, "speakers": tuple(value["speakers"])})
