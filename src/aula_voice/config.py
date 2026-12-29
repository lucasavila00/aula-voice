"""Settings of the student model. See docs/model.md."""

from dataclasses import asdict, dataclass

from .data.pins import LANGUAGE_EN, LANGUAGE_ES, LANGUAGE_PT
from .text import VOCAB_SIZE


MISAKI = "misaki"
AULA_EN = "aula-en"
AULA_PT = "aula-pt"
AULA_ES = "aula-es"
G2PS = (MISAKI, AULA_EN, AULA_PT, AULA_ES)
AVERAGE, FLOW = PROSODIES = ("average", "flow")


@dataclass(frozen=True)
class Config:
    # Audio: Kokoro's rate. One Kokoro duration frame (600 samples) is two student frames. A voice at 48 kHz (aula_voice.to_48k)
    # has twice the samples in each hop and window, so a frame is 12.5 ms and a bin 40 Hz of the head at both rates.
    sample_rate: int = 24000
    hop: int = 300
    n_fft: int = 1200
    n_mels: int = 80
    f0_min: float = 50.0
    f0_max: float = 600.0
    pitch_reference_hz: float = 200.0
    speakers: tuple[str, ...] = ("bf_emma",)
    # The language of the text. English is the default and is omitted from to_dict, so an old
    # checkpoint and an English config.json stay loadable. A Portuguese run writes "pt-BR" and a
    # Spanish run writes "es-419".
    # The speaker name is a label: the embedding is by index, and one voice is id 0.
    language: str = LANGUAGE_EN
    # Which parts of the student to build. "full" is everything and is omitted from to_dict, so an
    # English checkpoint and an English config.json keep their bytes. "durations" is the text encoder
    # and the duration predictor only (issue #165).
    parts: str = "full"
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
    # What gives the pitch, the voicing and the energy of a frame: "average" (one linear layer, which learns the average of
    # the ways to say a text), or "flow" (aula_voice.flow: it samples one way, issue #184). Omitted from to_dict when "average".
    prosody: str = AVERAGE
    # The same for the frames of each token (issue #224). Omitted from to_dict when "average".
    durations: str = AVERAGE
    # The head: ConvNeXt blocks, then magnitude and phase, then an inverse STFT.
    head_channels: int = 256
    head_inner: int = 768
    head_blocks: int = 8
    head_kernel: int = 7
    # The size of the inverse STFT of the head (issue #90, arm 15): 0 is n_fft (1,200). A whole number of
    # hops, at least two. A larger size gives finer bins, so high harmonics get bins of their own; a smaller
    # size (600, issue #122) gives finer time, so a stop and the next vowel do not share one 50 ms window.
    # The hop stays 300, and the window is the whole size. Only the head changes; the labels and the mel
    # targets keep n_fft.
    head_fft: int = 0
    # The head choice: "convnext" (the head above), or "convnext-src" (the ConvNeXt head with the STFT of a
    # harmonic source at F0 as input, and its phase as the base of the output phase, issues #78 and #90).
    head: str = "convnext"
    # The start value of the output bias of the aperiodic part (Config.source_aperiodic): the log magnitude.
    # The aperiodic part starts quiet, so the harmonic part carries the sound at the start of training.
    aperiodic_bias: float = -3.0
    # The start phases of the harmonics of the source (issue #85): "seeded", the only choice left (a fixed start
    # phase for each harmonic from a seeded table, model.SEEDED_PHASES: no sharp peak, as Kokoro's sine source,
    # but the same on every run). The key stays in config.json: aula checks it.
    source_phase: str = "seeded"
    # The aperiodic part of the head convnext-src (issue #101): a third output for each bin, the log magnitude
    # of a part made from noise in time (model.time_noise: the same on every run), added to the harmonic part.
    # The head can then make breath and noise between the harmonics without a periodic phase. False: no such
    # part (arm 16).
    source_aperiodic: bool = False
    harmonic_limit: float = 0.47   # the highest harmonic of the source, as a fraction of the sample rate
    # The soft edge of the source of the head convnext-src (issue #138), in octaves: with a lowered
    # harmonic_limit, the source goes on above the limit for this many octaves, its level falling from 1 to 0
    # (a raised cosine). The head's input sees the source up to the end of the edge; the output phase is
    # the source's only below the limit. 0: no edge (arm 35).
    source_fade: float = 0.0
    # Real noise in the highs of unvoiced sounds, with source_aperiodic: in a frame with voicing 0, the bins above
    # this frequency (Hz) are the noise in time only, at the level of the two parts together. A voiced frame
    # does not change. 0: off.
    unvoiced_noise: float = 0.0
    # With unvoiced_noise: all the bins of a breath are the noise (issue #201). A breath is an unvoiced frame with an
    # energy far below that of the loudest frame of the text (model.noise_limit). False: a breath is as any unvoiced frame.
    breath_noise: bool = False
    # The level of the highs is an input of the sound part (aula_voice.levels): in a voiced frame, the levels of 35 bands of
    # 200 Hz from 5 to 12 kHz, and at 48 kHz of 8 bands of 1,000 Hz from 12 to 20 kHz. The teacher's highs have dark and bright spots there that differ from take to take, so without
    # this input the voice learns their average, an even haze. False: no such input.
    high_levels: bool = False
    # The highs of a voiced frame get sharp pulses, one in each period (model.ConvNeXtSourceHead), with source_aperiodic and a lowered
    # harmonic_limit. Without them the pulses above the limit are blurred, which is a buzz. False: no such part.
    pops: bool = False
    # How lively the voice reads, with prosody "flow" (aula_voice.lively, issue #240): an input of the network of the pitch, one
    # number for a text. 0 is the mean of the teacher's recordings, and 1 is one standard deviation more. None: no such input.
    lively: float | None = None
    # The networks of the lengths and of the pitch read the text with their own copy of `tokens`, `encoder` and `prosody_stack`
    # (`reading_tokens`, `reading_encoder`, `reading_stack`), which learns with them (aula_voice.learn_reading). The sound part
    # keeps the states that it knows. False: one text part for all.
    reading_encoder: bool = False
    # How many numbers a language model gives for the word of each token (aula_voice.meaning, and aula_voice.text_model in a release),
    # or the G2P for each token (aula_voice.g2p.states, a test). One linear layer adds them to the token of the text part
    # of the reading, or to that of the only text part. 0: the voice knows the sounds of the text only.
    text_states: int = 0
    # tiny-voca's rule "a vowel is voiced": the frames of a vowel token are kept voiced in training's
    # free-running prosody, in synthesis and in the export. It corrects a pitch tracker that misses low,
    # creaky vowels. Run 4 (issue #63) has no tracker: its voicing is Kokoro's own, so the rule is off.
    voiced_vowels: bool = True
    # The duration labels: "kokoro" (Kokoro's own durations, one token late against the audio: the
    # window of token i holds the sound of token i + 1, issue #70), or "own-sound" (corrected so that
    # each window holds its own token's sound, issue #81; aula_voice.data.durfix). The model learns
    # the durations of its set, so this says how to read the durations that it gives.
    duration_labels: str = "kokoro"
    # The phonemes that the voice reads: "misaki" (and eSpeak NG's for Portuguese and Spanish), or "aula-en", "aula-pt" and
    # "aula-es" (the symbols and the conventions of docs/g2p.md). It is not a version of the G2P: each version writes these phonemes. aula's engine refuses a name that it does not know.
    g2p: str = MISAKI
    # The equalizer of the voice: {"gain": dB, "filters": [...], "voiced_filters": [...]}, as docs/model.md ("The equalizer") has it. aula's engine applies
    # it to each sentence, and checks its values. Nothing here uses it: the model, the training, the measurements and the ONNX
    # graph have the sound before it. None: no equalizer.
    eq: dict | None = None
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
        if self.source_phase not in SOURCE_PHASES:
            raise ValueError(f"source_phase must be one of {SOURCE_PHASES}")
        if self.source_aperiodic and self.head != "convnext-src":
            raise ValueError("source_aperiodic is for the head convnext-src")
        if not 0 < self.harmonic_limit < 0.5:
            raise ValueError("harmonic_limit is a fraction of the sample rate, between 0 and 0.5")
        if self.source_fade < 0 or (self.source_fade and (
                self.head != "convnext-src" or self.harmonic_limit >= Config.harmonic_limit or self.harmonic_limit * 2 ** self.source_fade >= 0.5)):
            raise ValueError("source_fade is not negative, and is for the head convnext-src with "
                             "a lowered harmonic_limit; limit x 2^source_fade stays below 0.5")
        if self.unvoiced_noise and not (self.source_aperiodic and 0 < self.unvoiced_noise < self.sample_rate / 2):
            raise ValueError("unvoiced_noise is a frequency in Hz below half the sample rate, and needs source_aperiodic")
        if self.pops and not (self.source_aperiodic and self.harmonic_limit < Config.harmonic_limit):
            raise ValueError("pops needs source_aperiodic and a lowered harmonic_limit")
        if self.breath_noise and not self.unvoiced_noise:
            raise ValueError("breath_noise needs unvoiced_noise")
        if self.prosody not in PROSODIES:
            raise ValueError(f"prosody must be one of {PROSODIES}")
        if self.durations not in PROSODIES or self.durations == FLOW and self.parts != "full":
            raise ValueError(f"durations must be one of {PROSODIES}, and a timing model has {AVERAGE}")
        if self.reading_encoder and not self.prosody == self.durations == FLOW:
            raise ValueError(f"reading_encoder needs prosody and durations {FLOW}")
        if self.duration_labels not in DURATION_LABELS:
            raise ValueError(f"duration_labels must be one of {DURATION_LABELS}")
        if self.g2p not in G2PS:
            raise ValueError(f"g2p must be one of {G2PS}")
        if self.head_fft and (self.head_fft % self.hop or self.head_fft < 2 * self.hop):
            raise ValueError("head_fft is a whole number of hops, at least two")
        if self.language not in (LANGUAGE_EN, LANGUAGE_PT, LANGUAGE_ES):
            raise ValueError(f"language must be {LANGUAGE_EN}, {LANGUAGE_PT} or {LANGUAGE_ES}")
        if self.parts not in PARTS:
            raise ValueError(f"parts must be one of {PARTS}")

    @property
    def istft_fft(self):
        """The size (and window) of the head's inverse STFT."""
        return self.head_fft or self.n_fft

    def to_dict(self):
        """The settings. With the default head, the head choice and the settings of the other heads are not
        written, so the dict (and the checkpoints and config.json) stay as they were before the choice.
        Each other head writes only its own settings. In the same way, `voiced_vowels` is written only when
        it is off, `duration_labels` only when it is not "kokoro", `g2p` only when it is not misaki, `language` only when it is not English, `eq` only when the voice has one,
        and `parts` only when it is not the full student."""
        value = asdict(self)
        del value["aperiodic_bias"]   # a start value of training only: never written
        if self.head == "convnext":
            for name in SOURCE_FIELDS:
                del value[name]
        if self.voiced_vowels:
            del value["voiced_vowels"]
        if self.duration_labels == "kokoro":
            del value["duration_labels"]
        if self.g2p == MISAKI:   # the same
            del value["g2p"]
        if self.prosody == AVERAGE:   # the same
            del value["prosody"]
        if self.durations == AVERAGE:   # the same
            del value["durations"]
        if self.eq is None:   # the same
            del value["eq"]
        if not self.head_fft:   # the same
            del value["head_fft"]
        if not self.source_aperiodic:   # the same: the checkpoints of arm 16 stay as they were
            del value["source_aperiodic"]
        if not self.source_fade:   # the same: the checkpoints of arm 35 stay as they were
            del value["source_fade"]
        if not self.unvoiced_noise:   # the same
            del value["unvoiced_noise"]
        if not self.breath_noise:   # the same
            del value["breath_noise"]
        if not self.high_levels:   # the same
            del value["high_levels"]
        if not self.pops:   # the same
            del value["pops"]
        if self.lively is None:   # the same
            del value["lively"]
        if not self.reading_encoder:   # the same
            del value["reading_encoder"]
        if not self.text_states:   # the same
            del value["text_states"]
        if self.language == LANGUAGE_EN:   # the same: old checkpoints and English config.json have no language
            del value["language"]
        if self.parts == "full":   # the same: old checkpoints and English config.json have no parts
            del value["parts"]
        return value

    @classmethod
    def from_dict(cls, value):
        """The Config of `to_dict` or of the `student_config` of a release's config.json. A setting of REMOVED
        at its old fixed value is dropped (the config.json of v0.2.10 has every setting). Another value is a
        model of a removed experiment: an error."""
        value = dict(value)
        if value.get("head") == "convnext-src" and "source_phase" not in value:
            # to_dict did not write the pulse source (issue #85), which was removed.
            raise ValueError("the setting source_phase pulse was removed with its experiment; only seeded loads")
        for name, default in REMOVED.items():
            if name in value and value.pop(name) != default:
                raise ValueError(f"the setting {name} was removed with its experiment; only {default!r} loads")
        value.setdefault("language", LANGUAGE_EN)  # a checkpoint with no language is English
        value.setdefault("parts", "full")  # a checkpoint with no parts is the whole student
        return cls(**{**value, "speakers": tuple(value["speakers"])})


HEADS = ("convnext", "convnext-src")
DURATION_LABELS = ("kokoro", "own-sound")
PARTS = ("full", "durations")
SOURCE_PHASES = ("seeded",)
SOURCE_FIELDS = ("head", "harmonic_limit", "source_phase")   # the head "convnext-src"
# The settings of removed experiments, at the only value that the code still makes:
# - tiny-voca's source-filter head (run 3, issue #45): synth_hop, noise_hop, cep_causal, cep_anti, noise_cep.
# - the harmonic head (issue #78): harmonic_gain_bias, aperiodic_cap.
# - the stable source features of the head convnext-src (issue #99, arm 18): src_features ("phase" is kept).
# - the fixed phase table of the aperiodic part (issues #101 and #146): aperiodic_noise ("time" is kept). The
#   checkpoints and releases with the table (arm 36 and earlier, v0.2.11 and earlier) have no key: they load
#   with the noise in time, which is not the sound that they learned.
# - the text context encoder of arm 40 (issue #143, Kokoro's PL-BERT): context (False is kept). The config.json
#   of v0.0.1-george has it; aula_voice.release still writes it, because aula's engine checks it.
REMOVED = {"synth_hop": 150, "noise_hop": 75, "cep_causal": 80, "cep_anti": 16, "noise_cep": 32,
           "harmonic_gain_bias": -2.5, "aperiodic_cap": 0.0, "src_features": "phase", "aperiodic_noise": "time",
           "context": False}
