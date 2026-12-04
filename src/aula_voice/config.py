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
    # The head choice: "convnext" (the head above), "source-filter" (tiny-voca's head, issue #45) or
    # "harmonic" (the ConvNeXt head with a pulse-train source at F0, issue #78).
    head: str = "convnext"
    # The harmonic head: the start values of the output biases (log gain of the source, log magnitude of
    # the aperiodic part). The source has unit power; speech is about 20 dB below it. The aperiodic part
    # starts quiet, so the source carries the voiced sound from the start of training.
    harmonic_gain_bias: float = -2.5
    aperiodic_bias: float = -3.0
    # The voiced limit of the harmonic head (issue #78): in voiced frames, the magnitude of the aperiodic
    # part in each bin is at most this x the gain of the source x the RMS magnitude of the source's bins,
    # so the voiced sound must come from the source. 0: no limit (the head of PR #80).
    aperiodic_cap: float = 0.0
    # The start phases of the harmonics of the harmonic head's source (issue #85): "pulse" (all at 0: a
    # pulse train, one sharp peak in each period) or "seeded" (a fixed start phase for each harmonic from
    # a seeded table, model.SEEDED_PHASES: no sharp peak, as Kokoro's sine source, but the same on every run)
    # or "minphase" (issue #90: in each frame, the phase of each harmonic is the minimum phase of the gain
    # at that frequency, as a vocoder with a minimum-phase filter; model.minimum_phase) or "minphase-hf"
    # (the minimum phase, with the seeded phases added above 3 kHz in a smooth step to 5 kHz) or
    # "seeded-hfmin" (the seeded phases, with the minimum phase in their place above 3 kHz, the same step).
    source_phase: str = "pulse"
    # "seeded-hfmin" only: above the crossover, the phase is the minimum phase plus this share (0 to 1) of the
    # seeded start phase (issue #90): 0 is seeded-hfmin, 1 the seeded phases plus the minimum phase.
    hf_phase_mix: float = 0.0
    # "seeded-hfmin" only: the crossover (Hz) where the smooth step from the seeded to the minimum phase starts
    # (it ends 2 kHz higher; model.MINPHASE_HF_WIDTH).
    hf_phase_from: float = 3000.0
    # tiny-voca's source-filter head, with its hops scaled to our hop of 300 (tiny-voca: 256, 128 and 64):
    # two harmonic and four noise sub-frames in each frame, each window four of its hops.
    synth_hop: int = 150
    noise_hop: int = 75
    cep_causal: int = 80
    cep_anti: int = 16
    noise_cep: int = 32
    harmonic_limit: float = 0.47   # also the highest harmonic of the harmonic head's source
    # tiny-voca's rule "a vowel is voiced": the frames of a vowel token are kept voiced in training's
    # free-running prosody, in synthesis and in the export. It corrects a pitch tracker that misses low,
    # creaky vowels. Run 4 (issue #63) has no tracker: its voicing is Kokoro's own, so the rule is off.
    voiced_vowels: bool = True
    # The duration labels: "kokoro" (Kokoro's own durations, one token late against the audio: the
    # window of token i holds the sound of token i + 1, issue #70), or "own-sound" (corrected so that
    # each window holds its own token's sound, issue #81; aula_voice.data.durfix). The model learns
    # the durations of its set, so this says how to read the durations that it gives.
    duration_labels: str = "kokoro"
    max_tokens: int = 512
    max_frames: int = 6000
    energy_mean: float = -4.0
    energy_scale: float = 2.0

    def __post_init__(self):
        if self.n_fft != 4 * self.hop:
            raise ValueError("the inverse STFT overlap-add assumes a window of four hops")
        if self.channels % self.heads or (self.channels // self.heads) % 2:
            raise ValueError("channels must be divisible by heads with an even head width")
        if self.head not in HEADS:
            raise ValueError(f"head must be one of {HEADS}")
        if self.aperiodic_cap < 0 or (self.aperiodic_cap and self.head != "harmonic"):
            raise ValueError("aperiodic_cap is for the harmonic head, and not negative")
        if self.source_phase not in SOURCE_PHASES or (self.source_phase != "pulse" and self.head != "harmonic"):
            raise ValueError(f"source_phase must be one of {SOURCE_PHASES}, and is for the harmonic head")
        if not 0 <= self.hf_phase_mix <= 1 or (self.hf_phase_mix and self.source_phase != "seeded-hfmin"):
            raise ValueError("hf_phase_mix is from 0 to 1, and is for the seeded-hfmin source")
        if self.hf_phase_from <= 0 or (self.hf_phase_from != 3000.0 and self.source_phase != "seeded-hfmin"):
            raise ValueError("hf_phase_from is above 0 Hz, and is for the seeded-hfmin source")
        if self.duration_labels not in DURATION_LABELS:
            raise ValueError(f"duration_labels must be one of {DURATION_LABELS}")
        if self.head == "source-filter":
            for hop in (self.synth_hop, self.noise_hop):
                if self.hop % hop:
                    raise ValueError("the source-filter hops must divide the hop")
            if self.cep_causal + self.cep_anti >= 2 * self.synth_hop or self.noise_cep >= 2 * self.noise_hop:
                raise ValueError("cepstrum orders must be below half the synthesis FFT size")

    @property
    def synth_fft(self):
        return 4 * self.synth_hop

    @property
    def noise_fft(self):
        return 4 * self.noise_hop

    def to_dict(self):
        """The settings. With the default head, the head choice and the settings of the other heads are not
        written, so the dict (and the checkpoints and config.json) stay as they were before the choice.
        Each other head writes only its own settings. In the same way, `voiced_vowels` is written only when
        it is off, and `duration_labels` only when it is not "kokoro"."""
        value = asdict(self)
        keep = {"convnext": (), "source-filter": SOURCE_FILTER_FIELDS, "harmonic": HARMONIC_FIELDS}[self.head]
        for name in {*SOURCE_FILTER_FIELDS, *HARMONIC_FIELDS} - set(keep):
            del value[name]
        if not self.aperiodic_cap:   # written only when on: the checkpoints of PR #80 stay as they were
            value.pop("aperiodic_cap", None)
        if self.voiced_vowels:
            del value["voiced_vowels"]
        if self.source_phase == "pulse":   # the same
            value.pop("source_phase", None)
        if not self.hf_phase_mix:   # the same
            value.pop("hf_phase_mix", None)
        if self.hf_phase_from == 3000.0:   # the same
            value.pop("hf_phase_from", None)
        if self.duration_labels == "kokoro":
            del value["duration_labels"]
        return value

    @classmethod
    def from_dict(cls, value):
        return cls(**{**value, "speakers": tuple(value["speakers"])})


HEADS = ("convnext", "source-filter", "harmonic")
DURATION_LABELS = ("kokoro", "own-sound")
SOURCE_FILTER_FIELDS = ("head", "synth_hop", "noise_hop", "cep_causal", "cep_anti", "noise_cep", "harmonic_limit")
HARMONIC_FIELDS = ("head", "harmonic_limit", "harmonic_gain_bias", "aperiodic_bias", "aperiodic_cap", "source_phase",
                   "hf_phase_mix", "hf_phase_from")
SOURCE_PHASES = ("pulse", "seeded", "minphase", "minphase-hf", "seeded-hfmin")
