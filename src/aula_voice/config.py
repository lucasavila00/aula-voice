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
    # The size of the inverse STFT of the head (issue #90, arm 15): 0 is n_fft (1,200). A larger size
    # (a whole number of hops) gives finer bins, so high harmonics get bins of their own. The hop stays 300,
    # and the window is the whole size. Only the head changes; the labels and the mel targets keep n_fft.
    head_fft: int = 0
    # The head choice: "convnext" (the head above), "source-filter" (tiny-voca's head, issue #45) or
    # "harmonic" (the ConvNeXt head with a pulse-train source at F0, issue #78) or "convnext-src" (the
    # ConvNeXt head with the STFT of that source as input, and its phase as the base of the output phase,
    # issue #90).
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
    # a seeded table, model.SEEDED_PHASES: no sharp peak, as Kokoro's sine source, but the same on every run).
    source_phase: str = "pulse"
    # The source features of the head convnext-src (issue #99): "phase" (arm 14: the log magnitude and the
    # cosine and sine of the source phase of each bin) or "stable" (the log magnitude and the cosine and sine
    # of the phase step of each bin from the frame before: they do not follow the running phase).
    src_features: str = "phase"
    # The aperiodic part of the head convnext-src (issue #101): a third output for each bin, the log magnitude
    # of a part whose phase comes from a fixed table (model.NOISE_PHASES: a hash of the frame and the bin, the
    # same on every run), added to the harmonic part. The head can then make breath and noise between the
    # harmonics without a periodic phase. False: no such part (arm 16).
    source_aperiodic: bool = False
    # The mix of two phases of the head convnext-src (issue #115): a third output for each bin, a mix logit v.
    # The spectrum of each bin is M x (m x e^(i (source phase + trunk phase)) + (1 - m) x e^(i noise phase)),
    # with m = sigmoid(v) x the voicing of the condition. An unvoiced frame gets only the noise phase (the
    # fixed table of source_aperiodic), so its noise has no pitch. It replaces the aperiodic part: the two are
    # not used together. False: no mix (arm 23).
    source_mix: bool = False
    # How the mix m is made (issue #115): "free" (sigmoid(v) x voicing), "voicing" (m = the voicing: a voiced
    # frame keeps the harmonic phase in every bin, an unvoiced frame gets only the noise phase), or "high"
    # (as "free" above source_mix_cutoff Hz, 1 x voicing below it, and v smoothed over 5 frames).
    source_mix_mode: str = "free"
    source_mix_cutoff: float = 3000.0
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
        if self.source_phase not in SOURCE_PHASES or (self.source_phase != "pulse" and self.head not in SOURCED):
            raise ValueError(f"source_phase must be one of {SOURCE_PHASES}, and is for the heads {SOURCED}")
        if self.src_features not in SRC_FEATURES or (self.src_features != "phase" and self.head != "convnext-src"):
            raise ValueError(f"src_features must be one of {SRC_FEATURES}, and is for the head convnext-src")
        if self.source_aperiodic and self.head != "convnext-src":
            raise ValueError("source_aperiodic is for the head convnext-src")
        if self.source_mix and (self.head != "convnext-src" or self.source_aperiodic):
            raise ValueError("source_mix is for the head convnext-src, and replaces source_aperiodic")
        if self.source_mix_mode not in ("free", "voicing", "high"):
            raise ValueError("source_mix_mode must be free, voicing or high")
        if not 0 < self.harmonic_limit < 0.5:
            raise ValueError("harmonic_limit is a fraction of the sample rate, between 0 and 0.5")
        if self.duration_labels not in DURATION_LABELS:
            raise ValueError(f"duration_labels must be one of {DURATION_LABELS}")
        if self.head_fft and (self.head_fft % self.hop or self.head_fft < self.n_fft or self.head == "source-filter"):
            raise ValueError("head_fft is a whole number of hops, at least n_fft, and not for the source-filter head")
        if self.head == "source-filter":
            for hop in (self.synth_hop, self.noise_hop):
                if self.hop % hop:
                    raise ValueError("the source-filter hops must divide the hop")
            if self.cep_causal + self.cep_anti >= 2 * self.synth_hop or self.noise_cep >= 2 * self.noise_hop:
                raise ValueError("cepstrum orders must be below half the synthesis FFT size")

    @property
    def istft_fft(self):
        """The size (and window) of the head's inverse STFT."""
        return self.head_fft or self.n_fft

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
        keep = {"convnext": (), "source-filter": SOURCE_FILTER_FIELDS, "harmonic": HARMONIC_FIELDS,
                "convnext-src": SOURCE_FIELDS}[self.head]
        for name in {*SOURCE_FILTER_FIELDS, *HARMONIC_FIELDS} - set(keep):
            del value[name]
        if not self.aperiodic_cap:   # written only when on: the checkpoints of PR #80 stay as they were
            value.pop("aperiodic_cap", None)
        if self.voiced_vowels:
            del value["voiced_vowels"]
        if self.source_phase == "pulse":   # the same
            value.pop("source_phase", None)
        if self.duration_labels == "kokoro":
            del value["duration_labels"]
        if not self.head_fft:   # the same
            del value["head_fft"]
        if self.src_features == "phase":   # the same: the checkpoints of arm 14 stay as they were
            del value["src_features"]
        if not self.source_aperiodic:   # the same: the checkpoints of arm 16 stay as they were
            del value["source_aperiodic"]
        if not self.source_mix:   # the same: the checkpoints of arm 23 stay as they were
            del value["source_mix"]
        if self.source_mix_mode == "free":   # the same: the checkpoints of arm 26 stay as they were
            del value["source_mix_mode"]
        if self.source_mix_cutoff == 3000.0:
            del value["source_mix_cutoff"]
        return value

    @classmethod
    def from_dict(cls, value):
        return cls(**{**value, "speakers": tuple(value["speakers"])})


HEADS = ("convnext", "source-filter", "harmonic", "convnext-src")
SOURCED = ("harmonic", "convnext-src")   # the heads with a harmonic source (model.SourcedHead)
DURATION_LABELS = ("kokoro", "own-sound")
SRC_FEATURES = ("phase", "stable")
SOURCE_FILTER_FIELDS = ("head", "synth_hop", "noise_hop", "cep_causal", "cep_anti", "noise_cep", "harmonic_limit")
HARMONIC_FIELDS = ("head", "harmonic_limit", "harmonic_gain_bias", "aperiodic_bias", "aperiodic_cap", "source_phase")
SOURCE_PHASES = ("pulse", "seeded")
SOURCE_FIELDS = ("head", "harmonic_limit", "source_phase")   # the head "convnext-src"
