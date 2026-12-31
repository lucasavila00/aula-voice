"""Pretrain a voice: it learns to speak from the recordings of its teacher. This is the main training of the pretraining.

    uv run --frozen python -m aula_voice.pretrain --data <data folder> --out <run folder> --steps 250000

Changed from tiny-voca's src/tiny_voca/train.py (https://github.com/n4ze3m/tiny-voca, Apache-2.0,
see NOTICE). The recipe is tiny-voca's:
- Two phases: spectral losses (multi-resolution STFT and log mel on the output, the mel loss of the
  plan) until `--gan-start`, then also the adversarial loss with tiny-voca's multi-period and
  multi-resolution discriminators on random crops of the audio. The adversarial gradient is scaled
  to `--gan-ratio` of the reconstruction gradient at the waveform, as in tiny-voca.
- Durations: squared error on log(1 + frames). Pitch (L1 and the spread of each utterance),
  voicing (cross entropy) and energy (L1), as in tiny-voca. An auxiliary mel head on frame
  transformer B (training only).
- Teacher forcing: frame transformer B gets the recorded pitch, voicing and energy, then, after
  `--teacher-hold` steps, more and more often its own predictions. The head always gets the
  recorded ones, because the audio target follows them (tiny-voca's oscillator always followed
  the recorded pitch for the same reason).
- Whole utterances in batches of similar length (`--batch-frames`, `--max-batch`).

Changes: the new head and hop 300; no pause output (every Kokoro token has frames); the data is
the shards of `aula_voice.data`; bf16 or fp16 mixed precision; checkpoints by time, at a signal
and at the end, written to a temporary file and renamed, the last 2 kept, and a
permanent milestone every `--milestone-every` steps; the run resumes by itself from the last
checkpoint in `--out`, and `--steps` may grow then: no schedule depends on it; validation samples and an ONNX export
check every `--sample-every` steps.
`--head convnext-src` gives a harmonic source at F0 to the ConvNeXt head as input (issues #78 and #90).
`--parts durations` trains only the text encoder and the duration predictor (issue #165). The loss is
the duration loss alone, at weight 1. There is no adversarial phase, no critics and no audio check.
`--sound-part` trains only the acoustic stack and the head of a voice, with the mel loss of Vocos and the critics
of Vocos and BigVGAN v2 (`aula_voice.critics`, `aula_voice.bigvgan_critics`) in place of all the losses above.
With `--text-part`, what the sound part reads of the text (`TEXT_PART`) trains too: for a language that is new to the voice.
With `--own-curves`, it also trains on the curves that the voice itself gives, and learns holes as deep as the teacher's (`aula_voice.holes`).
"""

import argparse
import contextlib
import copy
import dataclasses
import json
import math
import os
import signal
import sys
import tempfile
import time
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from . import bigvgan_critics
from . import critics as vocos_critics
from . import holes
from .config import AULA_EN, AULA_ES, AULA_PT, HEADS, LANGUAGE_EN, LANGUAGE_ES, LANGUAGE_PT, MISAKI, PARTS, SOURCE_PHASES, Config
from .data.pins import KOKORO_VOICE
from .dataset import PITCH_LABELS, BucketSampler, Clips, collate
from .losses import (Discriminators, FrameMel, NoiseRegion, PhaseLoss, ProsodyCritic, SpectralLoss, discriminator_loss,
                     generator_gan_loss, masked_mean)
from .levels import high_levels
from .model import Student, noise_limit

CHECKPOINT_FORMAT = 1
WEIGHTS = {"duration": 1.0, "pitch": 2.0, "pitch_spread": 2.0, "voicing": 1.0, "energy": 1.0, "mel_head": 2.0,
           "stft": 2.0, "mel": 10.0}
OWN_CLIPS = 4       # --own-curves: the clips of the second pass of a step
KEEP_MEAN = 0.98    # --own-curves: the voice of a milestone is the running mean of the weights, that keeps this part at each step
SEMITONES = 12 / math.log(2)
# Normalization of the log mel target of the auxiliary mel head (tiny-voca's mel_mean, mel_scale).
MEL_MEAN, MEL_SCALE = -5.0, 5.0
# Settings that may change when a run resumes: they do not change what is trained.
FREE = ("steps", "out", "data", "device", "precision", "save_minutes", "max_minutes", "log_every", "eval_every",
        "sample_every", "samples", "validation_size", "keep", "no_preload", "init_from", "export_check",
        "milestone_every", "latest_every", "head",
        "pitch_labels", "source_phase", "head_fft",
        "source_aperiodic", "harmonic_limit", "source_fade", "unvoiced_noise", "breath_noise", "init_critics",
        "high_levels", "pops", "switch_data")
# `head`, `source_phase`, `head_fft`, `source_aperiodic`, `harmonic_limit`, `source_fade`, `unvoiced_noise` and
# `breath_noise` are in the model configuration, which a resume also checks; out
# of the recipe, a run with the default head has the same recipe as before the choice existed.
# The options of removed experiments that the recipes of older checkpoints hold, at the value that the code
# still trains: --head-only-mel (the fallback of the plan: the head alone on the mel spectrograms; never run).
REMOVED_RECIPE = {"head_only_mel": False}
# Flags of the head and of the adversarial phase. --parts durations rejects them when they are not
# the default: the user passed them. A default is the user not passing the flag.
DURATION_FLAG_ERRORS = (
    "head", "source_phase", "source_aperiodic", "harmonic_limit", "source_fade", "unvoiced_noise", "breath_noise", "head_fft",
    "init_critics",
    "gan_start", "gan_ratio", "gan_ramp", "feature_matching", "gan_scale_max",
    "phase_loss", "pitch_labels", "pitch_edge_frames", "stored_condition", "freeze_predictors", "short_windows",
    "sound_part",
)
# Flags of the losses and the critics that --sound-part does not have. It rejects them when they are not the default.
SOUND_PART_FLAG_ERRORS = (
    "gan_ratio", "gan_ramp", "feature_matching", "gan_scale_max", "grad_clip", "weights",
    "phase_loss", "pitch_edge_frames", "stored_condition", "freeze_predictors", "short_windows", "prosody_critic",
)
# The settings of the voice that the flags also give. With --sound-part, both must be the same.
SOUND_PART_CONFIG = ("head", "source_phase", "head_fft", "source_aperiodic", "harmonic_limit", "source_fade",
                     "unvoiced_noise", "breath_noise", "language")
# What the sound part hears of the text. With Config.reading_encoder, the networks of the pitch and of the lengths have a copy of their own.
TEXT_PART = ("tokens", "encoder", "prosody_stack")
# --short-windows (issue #143, arm 38): STFT terms, a phase term and a critic on short windows, which see edges
# of a few ms (the shortest of the default terms is 512 samples, 21 ms). Each new resolution has the weight of
# one resolution of its kind: the STFT terms are a mean over 3 resolutions, the phase term over 2.
SHORT_STFT = ((128, 32), (256, 64))
SHORT_PHASE = ((256, 64),)
SHORT_CRITIC = (256, 64)
# Written over every --latest-every steps, next to the rotating checkpoints (a rented machine can stop).
LATEST = "latest.pt"
# What --freeze-predictors keeps: the text encoder, the duration predictor and the prosody predictor.
FROZEN = tuple(f"model.{m}." for m in ("tokens", "voices", "encoder", "duration", "frame_voices", "frame_position",
                                       "prosody_stack", "prosody_head"))
# The export check: equal durations, and the ONNX audio at least this far above its difference from PyTorch.
# A relative rule: the float32 rounding difference grows with trained weights (an absolute 1e-4 held only
# on random weights; run 1 at step 100,000 has 8e-4, at 71 dB or more).
EXPORT_MIN_SNR_DB = 60.0
# The head convnext-src (issue #90) has its own rule. Its output phase and its input features follow the
# running phase of the source, so a rounding difference in F0 or in the source's STFT moves its output much
# more: the same PyTorch model gives 59 to 76 dB between the CPU and CUDA (no TF32) on the same input, and
# its ONNX graph gives 54 to 75 dB against PyTorch on validation clips of the 12k milestone of arm 14.
EXPORT_MIN_SNR_DB_SOURCE = 50.0


def snr_db(reference, other):
    """The signal-to-noise ratio of `other` against `reference`, in dB (inf when they are equal)."""
    error = float(np.sum((reference.astype(np.float64) - other) ** 2))
    if error == 0:
        return math.inf
    return 10 * math.log10(float(np.sum(reference.astype(np.float64) ** 2)) / error)


def contour(log_pitch, voiced):
    """The input of the prosody critic [B, T, 2]: the log pitch on voiced frames, scaled to about -2 to 2
    around George's 101 Hz, and the voicing."""
    return torch.stack(((log_pitch + 0.7) * 3 * voiced, voiced), dim=-1)


def step_spread(value, pairs):
    """The spread of the frame-to-frame steps of `value` over `pairs` (both frames sung), [B]."""
    return masked_std(value[:, 1:] - value[:, :-1], pairs)


def masked_std(value, mask):
    """Standard deviation per row over the masked positions, [B]."""
    count = mask.sum(1).clamp_min(1)
    mean = (value * mask).sum(1) / count
    return (((value - mean[:, None]).square() * mask).sum(1) / count + 1e-8).sqrt()


def duration_loss(model, batch):
    """Squared error of log(1 + frames), on the tokens that are not padding.

    The predictor learns the durations at speed 1: at inference the speed only divides them
    (model.predict_durations). A clip made at speed 0.9 has durations of about d / 0.9, so its
    target is d x 0.9. Returns the loss, the encoder state, the token mask and the speeds.
    """
    hidden, token_mask = model.encode(batch["tokens"], batch["token_lengths"], batch["speakers"])
    output = model.duration(hidden, token_mask)[..., 0].float()
    speeds = batch["speeds"][:, None].float()
    loss = masked_mean((output - torch.log1p(batch["durations"].float() * speeds)).square(), token_mask)
    return loss, hidden, token_mask, speeds


def refuse_flags(args, names, why):
    """The flags `names` are an error, unless left at the default."""
    defaults = {action.dest: action.default for action in parser()._actions}
    bad = [name for name in names if getattr(args, name) != defaults[name]]
    if not bad:
        return
    flags = ", ".join("--" + name.replace("_", "-") for name in bad)
    raise ValueError(f"{why}: {flags}")


class TrainingSystem(nn.Module):
    """The student and its training-only part: the auxiliary mel head."""

    def __init__(self, config, phase_loss=0.0, pitch_edge_frames=0, stored_condition=False,
                 freeze_predictors=False, short_windows=False, sound_part=False, text_part=False):
        super().__init__()
        # `--sound-part`: only the acoustic stack and the head train, on the labels, and with `--text-part` TEXT_PART. All other weights stay.
        self.sound_part, self.text_part = sound_part, text_part
        # `--short-windows`: the STFT and phase terms on short windows (SHORT_STFT, SHORT_PHASE).
        self.short_windows = short_windows
        # The weight of the phase loss (`--phase-loss`, issue #90); 0: off.
        self.phase_loss = phase_loss
        # Full pitch weight within this many frames of a change of the voicing label (issue #117): the predicted
        # pitch must not dip at the edges of a voiced stretch. 0: the interpolated pitch there counts at 0.1.
        self.pitch_edge_frames = pitch_edge_frames
        # Issue #120: the acoustic stack and the head get the set's stored condition (the student's own hard
        # prosody, the one Kokoro made the audio with: data/ownpitch.py) in every step.
        self.stored_condition = stored_condition
        # Issue #120: the text encoder and the predictors do not change, so the model's prosody stays the one that
        # the set's audio was made on. Only the acoustic stack, the head and the mel head train.
        self.freeze_predictors = freeze_predictors
        self.model = Student(config)
        if config.parts == "durations":
            return
        self.phase = PhaseLoss()
        self.mel_head = nn.Linear(config.channels, config.n_mels)
        self.spectral = SpectralLoss(config.sample_rate)
        if short_windows:
            self.short_spectral = SpectralLoss(config.sample_rate, resolutions=SHORT_STFT, mel=None)
            self.short_phase = PhaseLoss(resolutions=SHORT_PHASE)
        self.frame_mel = FrameMel(config.sample_rate, config.hop, config.n_fft, config.n_mels)

    def train(self, mode=True):
        super().train(mode)
        if self.sound_part:   # no dropout: the head gets what it gets in speech
            self.model.eval()
        return self

    def trainable(self):
        if self.sound_part:
            parts = ("acoustic_stack", "head", *(TEXT_PART if self.text_part else ()))
            return [p for name in parts for p in getattr(self.model, name).parameters()]
        if self.freeze_predictors:
            return [p for name, p in self.named_parameters() if not name.startswith(FROZEN)]
        return [p for name, p in self.named_parameters()]

    def objective(self, batch, teacher_probability, weights=WEIGHTS):
        """Loss on whole utterances. Returns ``(loss, terms, auxiliary)``."""
        if self.model.config.parts == "durations":
            return self._duration_objective(batch)
        if self.sound_part:
            return self._sound_objective(batch, weights)
        m, c = self.model, self.model.config
        # The speed rule is duration_loss. The frames below still use the real durations of the clip.
        duration, hidden, token_mask, speeds = duration_loss(m, batch)
        frames, frame_mask, lengths, owner = m.expand(hidden, batch["durations"], token_mask, batch["speakers"])
        if not torch.equal(lengths, batch["frame_lengths"]):
            raise ValueError("durations do not sum to the frame count")
        prosody_hidden, prediction = m.predict_prosody(frames, frame_mask, batch["tokens"])
        prediction, target = prediction.float(), batch["prosody"]
        trusted = batch["pitch_trusted"]
        # Recorded pitch counts fully; interpolated stretches only keep the curve continuous.
        pitch_weight = trusted + 0.1 * (1 - trusted)
        if self.pitch_edge_frames:
            change = (target[:, 1:, 1] != target[:, :-1, 1]).float()
            change = F.pad(change, (1, 0))   # frame t: the voicing changes between t - 1 and t
            k = self.pitch_edge_frames
            near = F.max_pool1d(change[:, None], 2 * k + 1, stride=1, padding=k)[:, 0]
            pitch_weight = torch.maximum(pitch_weight, near)
        pitch = masked_mean((prediction[..., 0] - target[..., 0]).abs(), frame_mask * pitch_weight)
        # Match each utterance's pitch spread as well (tiny-voca: an absolute-error fit alone is flat).
        sung = frame_mask * target[..., 1] * trusted
        enough = (sung.sum(1) >= 10).float()
        predicted_spread, recorded_spread = masked_std(prediction[..., 0], sung), masked_std(target[..., 0], sung)
        pitch_spread = masked_mean((predicted_spread - recorded_spread).abs(), enough)
        voicing = masked_mean(F.binary_cross_entropy_with_logits(prediction[..., 1], target[..., 1], reduction="none"),
                              frame_mask)
        energy = masked_mean((prediction[..., 2] - target[..., 2]).abs(), frame_mask)
        # What the model gives itself at inference: hard prosody, vowels voiced (Student.synthesize; no
        # vowel rule when Config.voiced_vowels is off: then `vowel_tokens` is all False).
        vowel = m.vowel_tokens[batch["tokens"]].gather(1, owner) & frame_mask
        own = prediction.detach().clone()
        own[..., 1] = torch.where(vowel, own[..., 1].clamp_min(2.0), own[..., 1])
        teacher = torch.rand(len(lengths), device=lengths.device) < teacher_probability
        condition = torch.where(teacher[:, None, None], target, m.hard_prosody(own))
        if self.stored_condition:
            if "condition" not in batch:
                raise ValueError("--stored-condition needs a set with condition.npy (data/ownpitch.py)")
            condition = batch["condition"].float()
        dtype = prosody_hidden.dtype
        acoustic = m.acoustic_stack((prosody_hidden + m.prosody_projection(condition.to(dtype))) * frame_mask[..., None],
                                    frame_mask)
        mel_target = (self.frame_mel(batch["wave"], frame_mask.shape[1]) - MEL_MEAN) / MEL_SCALE
        mel_head = masked_mean((self.mel_head(acoustic).float() - mel_target).abs().mean(-1), frame_mask)
        head_condition = condition if self.stored_condition else target
        wave = m.head(acoustic, head_condition, frame_mask)
        noise = (NoiseRegion(noise_limit(c, head_condition, frame_mask), c.hop, c.sample_rate)
                 if c.unvoiced_noise else None)

        def compare(module):
            """A loss of the audio. With a noise region, it is computed again in the backward pass (checkpoint):
            the levels need more memory than an 8 GB card has beside the critics."""
            inputs = (wave, batch["wave"], lengths * c.hop, noise)
            return module(*inputs) if noise is None else checkpoint(module, *inputs, use_reentrant=False)

        stft, mel = compare(self.spectral)
        terms = dict(duration=duration, pitch=pitch, pitch_spread=pitch_spread, voicing=voicing, energy=energy,
                     mel_head=mel_head, stft=stft, mel=mel)
        loss = sum(weights[name] * value for name, value in terms.items())
        if self.phase_loss:
            # Not in `reconstruction`: the adversarial scale stays as without the phase loss.
            phase_if, phase_gd = compare(self.phase)
            terms.update(phase=(phase_if + phase_gd) / 2, phase_if=phase_if, phase_gd=phase_gd)
            loss = loss + self.phase_loss * terms["phase"]
        if self.short_windows:
            # A mean over the short resolutions, weighted as that many resolutions of the default terms. Not in
            # `reconstruction`: the adversarial scale stays as without them.
            # Recomputed in the backward pass (checkpoint): on whole utterances at a hop of 32 samples, the
            # intermediate tensors would not fit beside the critics on an 8 GB card.
            short_stft, _ = checkpoint(self.short_spectral, wave, batch["wave"], lengths * c.hop, noise,
                                       use_reentrant=False)
            terms.update(stft_short=short_stft)
            loss = loss + weights["stft"] * short_stft * len(SHORT_STFT) / len(self.spectral.resolutions)
            if self.phase_loss:
                short_if, short_gd = checkpoint(self.short_phase, wave, batch["wave"], lengths * c.hop, noise,
                                                use_reentrant=False)
                terms.update(phase_short=(short_if + short_gd) / 2)
                loss = loss + self.phase_loss * terms["phase_short"] * len(SHORT_PHASE) / len(self.phase.resolutions)
        with torch.no_grad():
            predicted_frames = m.predict_durations(hidden, token_mask, speeds).sum(1)
            terms.update(
                base_loss=loss.detach(), teacher_fraction=teacher.float().mean(),
                pitch_error_semitones=SEMITONES * masked_mean((prediction[..., 0] - target[..., 0]).abs(), sung),
                pitch_spread_ratio=masked_mean(predicted_spread / recorded_spread.clamp_min(1e-3), enough),
                voicing_accuracy=masked_mean(((prediction[..., 1] > 0) == target[..., 1].bool()).float(), frame_mask),
                duration_length_ratio=(predicted_frames / lengths).mean(),
                duration_length_error=((predicted_frames - lengths).abs() / lengths).mean())
        # The prosody critic's inputs: the recorded and the predicted contour on the recorded voicing, and the
        # frame states of the text (no gradient through the condition).
        voiced = target[..., 1] * frame_mask
        auxiliary = {"wave": wave, "reconstruction": weights["stft"] * stft + weights["mel"] * mel,
                     "contour_real": contour(target[..., 0], voiced), "contour_fake": contour(prediction[..., 0], voiced),
                     "contour_frames": frames.detach(), "frame_mask": frame_mask}
        with torch.no_grad():
            # How steep the predicted pitch moves are against the recorded ones (1: as steep; the per-frame L1
            # loss alone gives about 0.6 at phrase ends).
            pairs = sung[:, 1:] * sung[:, :-1]
            terms["pitch_step_ratio"] = masked_mean(step_spread(prediction[..., 0], pairs)
                                                    / step_spread(target[..., 0], pairs).clamp_min(1e-3), enough)
        return loss, terms, auxiliary

    def _duration_objective(self, batch):
        """The duration loss alone, at weight 1. The batch needs tokens, durations, lengths, speakers, speeds."""
        m = self.model
        duration, hidden, token_mask, speeds = duration_loss(m, batch)
        loss = duration
        with torch.no_grad():
            predicted = m.predict_durations(hidden, token_mask, speeds).sum(1)
            lengths = batch["durations"].sum(1).clamp_min(1)
            terms = {
                "duration": duration,
                "base_loss": loss.detach(),
                "duration_length_ratio": (predicted / lengths).mean(),
                "duration_length_error": ((predicted - lengths).abs() / lengths).mean(),
            }
        return loss, terms, {}

    def sound_states(self, batch):
        """(the states of the frames for the sound part, their mask), with the lengths of the recording."""
        m = self.model
        # The states of the words (Config.text_states) are for the other side alone, which nothing here reads.
        known = torch.zeros(*batch["tokens"].shape, m.config.text_states, device=batch["tokens"].device) if m.config.text_states else None
        hidden, token_mask = m.encode(batch["tokens"], batch["token_lengths"], batch["speakers"], known)
        frames, mask, _, _ = m.expand(hidden, batch["durations"], token_mask, batch["speakers"])
        return m.prosody_stack(m.sides(frames)[0], mask), mask

    def sound(self, batch):
        """The sound [B, samples] of the voice on the labels. Only what trains has a gradient."""
        m, condition = self.model, batch["prosody"]
        with torch.set_grad_enabled(self.text_part and torch.is_grad_enabled()):
            states, mask = self.sound_states(batch)
        with torch.no_grad():
            levels = high_levels(batch["wave"], condition[..., 1], m.config.sample_rate) if m.config.high_levels else None
        # Computed again in the backward pass (checkpoint), after the critics: both do not fit on an 8 GB card at once.
        return checkpoint(lambda x: m.decode(x, condition, mask, levels), states, use_reentrant=False)

    def _sound_objective(self, batch, weights):
        """The spectral losses of the sound, for the validation. The training has its own losses (Trainer._sound_step)."""
        c, lengths = self.model.config, batch["frame_lengths"]
        mask = torch.arange(batch["prosody"].shape[1], device=lengths.device) < lengths[:, None]
        noise = (NoiseRegion(noise_limit(c, batch["prosody"], mask), c.hop, c.sample_rate) if c.unvoiced_noise else None)
        stft, mel = self.spectral(self.sound(batch), batch["wave"], lengths * c.hop, noise)
        return weights["stft"] * stft + weights["mel"] * mel, {"stft": stft, "mel": mel}, {}


def gradient_norm(parameters):
    return nn.utils.get_total_norm([p.grad for p in parameters if p.grad is not None])


def crops(fake, real, lengths, size, count):
    """Aligned random windows [B*count, size] from generated and recorded audio, plus the sample
    indices they cover ([B, count*size])."""
    size = min(size, int(lengths.min()))
    start = (torch.rand(len(lengths), count, device=fake.device) * (lengths[:, None] - size + 1)).long()
    index = (start[..., None] + torch.arange(size, device=fake.device)).flatten(1)
    return fake.gather(1, index).view(-1, size), real.gather(1, index).view(-1, size), index


def learning_rate(step, warmup, half_life):
    """Factor of the base rate: linear warm-up, then halving every ``half_life`` steps."""
    return min(1.0, (step + 1) / max(warmup, 1)) * 0.5 ** (step / half_life)


def teacher_probability(step, hold, ramp, final):
    """1 while the prosody predictor is still poor, then down to ``final``."""
    return 1.0 if step < hold else max(final, 1.0 - (1.0 - final) * (step - hold) / max(ramp, 1))


def pick_precision(requested, device):
    if requested != "auto":
        return requested
    if device.type != "cuda":
        return "fp32"
    return "bf16" if torch.cuda.get_device_capability(device)[0] >= 8 else "fp16"


def atomic_save(value, path):
    """Write to a temporary file in the same folder, flush it to the disk, then rename it: a cut
    write (a stopped machine, a full disk) never leaves a broken file at `path`."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def checkpoints(out):
    return sorted(Path(out).glob("checkpoint-*.pt"))


def write_wav(path, audio, sample_rate):
    import soundfile

    soundfile.write(str(path), np.asarray(audio, dtype=np.float32), sample_rate, subtype="PCM_16")


def manifest_settings(data) -> dict:
    """The settings of a set. A missing manifest is empty: the language is then English."""
    manifest = Path(data) / "manifest.json"
    if not manifest.is_file():
        return {}
    return json.loads(manifest.read_text()).get("settings") or {}


def duration_labels(data) -> str:
    """The kind of duration labels of a set (Config.duration_labels): "own-sound" when the set was made
    by `aula_voice.data durfix` (issue #81), else "kokoro"."""
    return "own-sound" if "durations" in manifest_settings(data) else "kokoro"


def set_g2p(of_set: dict) -> str:
    """The phonemes of a set (Config.g2p): those of our G2P when `aula_voice.data g2p` or `symbols` made it."""
    if "g2p" not in (of_set.get("text") or {}):
        return MISAKI
    return {LANGUAGE_EN: AULA_EN, LANGUAGE_PT: AULA_PT, LANGUAGE_ES: AULA_ES}[of_set.get("language", LANGUAGE_EN)]


def refuse_other_language(data, state) -> None:
    """Stop when `--init-from` is another language than the set. A missing language is English.
    The same language is the fine-tune, and it is allowed."""
    found = manifest_settings(data).get("language", LANGUAGE_EN)
    checkpoint = (state.get("config") or {}).get("language", LANGUAGE_EN)
    if found != checkpoint:
        raise ValueError(
            f"the set is {found} and the checkpoint is {checkpoint}: --init-from needs the same language"
        )



def load_matching(model, weights):
    """Load the weights of a checkpoint into `model`, except the head's weights whose shape changed (a new
    Config.head_fft changes the number of bins, issue #122): those keep their new initial values. Any other
    difference is an error. Returns the names of the weights that start fresh."""
    own = model.state_dict()
    fresh = sorted(k for k, v in own.items() if k in weights and weights[k].shape != v.shape)
    wrong = [k for k in fresh if not k.startswith("head.")]
    # Config.high_levels and Config.pops on a voice that had no such part
    new = {"head.level_in.weight", "head.level_out.weight", "head.pop_out.weight", "head.pop_out.bias"} & (set(own) - set(weights))
    if wrong or set(own) - new != set(weights):
        raise ValueError(f"the checkpoint does not fit the model: {wrong or sorted(set(own) ^ set(weights))}")
    fresh = sorted({*fresh, *new})
    model.load_state_dict({k: v for k, v in weights.items() if k not in fresh}, strict=False)
    return fresh


def set_voice(of_set: dict) -> str:
    """The name of the set's voice: `voice` of a Kokoro set (absent: bf_emma), or the voice of another
    teacher (`teacher.voice`: Ming's UK_George, issue #143)."""
    return of_set.get("voice") or (of_set.get("teacher") or {}).get("voice") or KOKORO_VOICE


def same_config(value, config):
    """True if the model configuration `value` of a checkpoint is `config`. It is read with Config.from_dict, so a
    setting of a removed experiment at its kept value (the "aperiodic_noise": "time" of arms 37 and 38) is
    not a change. The names of the voices are labels only: other names for the same number of voices are
    not a change (arm 37 began with the name bf_emma for George)."""
    try:
        old = Config.from_dict(value)
    except (TypeError, ValueError):
        return False
    if len(old.speakers) == len(config.speakers):
        old = dataclasses.replace(old, speakers=config.speakers)
    return old == config


def voice_of(state):
    """The weights of the voice of a checkpoint: with --own-curves, the running mean of what trains. A single step moves the levels up and down."""
    return {**state["model"], **(state.get("mean") or {})}


class Trainer:
    def __init__(self, args, log=print):
        self.args, self.log = args, log
        if args.parts == "durations":
            refuse_flags(args, DURATION_FLAG_ERRORS, "--parts durations trains no head and no adversarial phase")
        if args.sound_part:
            refuse_flags(args, SOUND_PART_FLAG_ERRORS, "--sound-part has its own losses and critics")
            if not args.init_from:
                raise ValueError("--sound-part needs --init-from")
        if args.sound_part != bool(args.critic_weights or args.no_critics):
            raise ValueError("--sound-part needs --critic-weights or --no-critics, and they need --sound-part")
        if args.pops and not args.sound_part:
            raise ValueError("--pops needs --sound-part")
        if args.high_levels and not args.sound_part:
            raise ValueError("--high-levels needs --sound-part")
        if args.text_part and (args.own_curves or not args.sound_part):
            raise ValueError("--text-part needs --sound-part, and no --own-curves: those are the curves of a text part that stays")
        if args.own_curves and not (args.high_levels and args.critic_weights):
            raise ValueError("--own-curves needs --high-levels and --critic-weights")
        if args.harmonic_limit != Config.harmonic_limit and args.head == "convnext":
            raise ValueError("--harmonic-limit is for the heads with a source, not for the head convnext")
        if args.init_critics and not args.init_from:
            raise ValueError("--init-critics needs --init-from")
        of_set = manifest_settings(args.data)
        language = of_set.get("language", LANGUAGE_EN)
        voice = set_voice(of_set)
        self.config = c = Config(head=args.head, source_phase=args.source_phase,
                                 head_fft=args.head_fft,
                                 source_aperiodic=args.source_aperiodic,
                                 harmonic_limit=args.harmonic_limit,
                                 source_fade=args.source_fade,
                                 unvoiced_noise=args.unvoiced_noise,
                                 breath_noise=args.breath_noise,
                                 voiced_vowels=args.pitch_labels == "tracker",
                                 duration_labels=duration_labels(args.data),
                                 g2p=set_g2p(of_set),
                                 speakers=(voice,),
                                 language=language,
                                 parts=args.parts)
        if args.sound_part:   # the voice as it is, with its networks that sample
            state = torch.load(args.init_from, map_location="cpu", weights_only=True, mmap=True)
            voice = Config.from_dict(state["config"])
            wrong = [name for name in SOUND_PART_CONFIG if getattr(voice, name) != getattr(c, name)]
            if wrong:
                raise ValueError(f"the voice has other settings: {wrong}")
            # The checkpoint may not say its phonemes: the set does.
            self.config = c = dataclasses.replace(voice, g2p=c.g2p, high_levels=args.high_levels, pops=args.pops)
            if args.own_curves and c.sample_rate != 48000:
                raise ValueError("--own-curves needs a voice at 48 kHz")
        self.device = torch.device(args.device)
        self.precision = pick_precision(args.precision, self.device)
        torch.manual_seed(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        self.train_set = Clips(args.data, "train", c, preload=not args.no_preload, pitch_labels=args.pitch_labels)
        self.validation_set = Clips(args.data, "validation", c, preload=not args.no_preload,
                                    pitch_labels=args.pitch_labels)
        if not len(self.train_set):
            raise ValueError("the data has no training clips")
        if not len(self.validation_set):
            log(json.dumps({"warning": "no validation clips: validating on training clips"}))
            self.validation_set = self.train_set
        self.validation_indices = list(range(min(args.validation_size, len(self.validation_set))))
        self.system = TrainingSystem(c, phase_loss=args.phase_loss,
                                     pitch_edge_frames=args.pitch_edge_frames,
                                     stored_condition=args.stored_condition,
                                     freeze_predictors=args.freeze_predictors,
                                     short_windows=args.short_windows,
                                     sound_part=args.sound_part, text_part=args.text_part).to(self.device)
        # Critics right after the student, as before: their initial weights draw the next random numbers.
        if args.parts == "durations":
            self.critics = None
        elif args.sound_part:
            self.critics = None if args.no_critics else vocos_critics.Weighted(
                (vocos_critics.load(c.sample_rate), bigvgan_critics.load(c.sample_rate)), args.critic_weights).to(self.device)
            self.mel_loss = vocos_critics.MelLoss(c.sample_rate).to(self.device)
            self.goals = holes.Goals(c.sample_rate, args.learning_rate, vocos_critics.BETAS, self.device) if args.own_curves else None
        else:
            resolutions = ((512, 128), (1024, 256), (2048, 512)) + ((SHORT_CRITIC,) if args.short_windows else ())
            self.critics = Discriminators(resolutions=resolutions).to(self.device)
        # The critic of pitch contours (`--prosody-critic`): none when off, so other runs draw the same numbers.
        self.prosody_critic = (ProsodyCritic(c.channels).to(self.device)
                               if args.parts != "durations" and args.prosody_critic else None)
        betas, critic_decay = (0.8, 0.99), 0.0
        if args.sound_part:
            betas, critic_decay = vocos_critics.BETAS, vocos_critics.WEIGHT_DECAY
        # The new weights of Config.high_levels start at 0 and have a long way to go: AdamW moves a weight by about the rate in a step.
        new = {id(p) for name, p in self.system.named_parameters() if ".level_" in name}
        groups = [{"params": [p for p in self.system.trainable() if (id(p) in new) == fast], "lr": args.learning_rate * rate}
                  for fast, rate in ((False, 1), (True, 20))]
        self.optimizer = torch.optim.AdamW([g for g in groups if g["params"]], lr=args.learning_rate, betas=betas,
                                           weight_decay=0.01)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda s: learning_rate(s, args.warmup, args.lr_half_life))
        fp16 = self.precision == "fp16"
        self.scaler = torch.amp.GradScaler(self.device.type, enabled=fp16)
        if self.critics is None:
            self.critic_optimizer = None
            self.critic_scheduler = None
            self.critic_scaler = None
        else:
            self.critic_optimizer = torch.optim.AdamW(self.critics.parameters(), lr=args.learning_rate, betas=betas,
                                                      weight_decay=critic_decay)
            self.critic_scheduler = torch.optim.lr_scheduler.LambdaLR(
                self.critic_optimizer, lambda s: learning_rate(s, 1, args.lr_half_life))
            self.critic_scaler = torch.amp.GradScaler(self.device.type, enabled=fp16)
        if self.prosody_critic is not None:
            self.prosody_optimizer = torch.optim.AdamW(self.prosody_critic.parameters(), lr=args.learning_rate,
                                                       betas=betas, weight_decay=0.0)
            self.prosody_scaler = torch.amp.GradScaler(self.device.type, enabled=fp16)
        self.sampler = BucketSampler(self.train_set.lengths, args.batch_frames, args.max_batch, args.seed)
        if args.own_curves:   # the clips with curves have a sampler of their own
            self.own = torch.load(args.own_curves, map_location="cpu", weights_only=True)
            self.own_clips = [i for i, row in enumerate(self.train_set.rows) if row["id"] in self.own]
            self.own_sampler = BucketSampler([self.train_set.lengths[i] for i in self.own_clips], args.batch_frames // 2, OWN_CLIPS, args.seed + 1)
        self.recipe = {k: v for k, v in vars(args).items() if k not in FREE}
        self.recipe["weights"] = {**WEIGHTS, **{k: float(v) for k, v in args.weights.items()}}
        if not args.phase_loss:   # written only when on: the recipes of older runs stay as they were
            del self.recipe["phase_loss"]
        for name in ("pitch_edge_frames", "stored_condition", "freeze_predictors", "short_windows", "prosody_critic",
                     "sound_part", "text_part", "critic_weights", "no_critics", "own_curves"):   # the same: written only when on
            if not self.recipe.get(name):
                self.recipe.pop(name, None)
        if args.parts == "full":   # omitted when it is the whole student: old recipes have no such key
            self.recipe.pop("parts", None)
        self.datasets = [self.train_set.fingerprint, self.validation_set.fingerprint]
        self.step, self.nonfinite = 0, 0
        self.mean = None   # KEEP_MEAN
        self.out = Path(args.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.resumed_from = None
        found = checkpoints(self.out)
        if (self.out / LATEST).is_file():
            found.append(self.out / LATEST)  # resume() reads them all and takes the newest step
        if found:
            self.resume(found)
        elif args.init_from:
            state = torch.load(args.init_from, map_location="cpu", weights_only=True)
            refuse_other_language(args.data, state)
            fresh = load_matching(self.system.model, voice_of(state))
            self.log(json.dumps({"init_from": str(args.init_from), "step": state.get("step"), "fresh": fresh}))
            if args.init_critics:
                self.system.mel_head.load_state_dict({k.removeprefix("mel_head."): v for k, v in state["system"].items()
                                                      if k.startswith("mel_head.")})
                self.critics.load_state_dict(state["critics"])
                if args.own_curves:
                    self.goals.start_from(state)
                if self.prosody_critic is not None and "prosody_critic" in state:
                    self.prosody_critic.load_state_dict(state["prosody_critic"])
                elif self.prosody_critic is not None:   # a voice that trained without it: it starts new
                    self.log(json.dumps({"init_critics": "the critic of pitch contours is new"}))
        if args.own_curves:   # the voice of --init-from, also after a resume
            self.first = copy.deepcopy(self.system.model).eval().requires_grad_(False)
            load_matching(self.first, voice_of(torch.load(args.init_from, map_location="cpu", weights_only=True)))

    # --- checkpoints ---------------------------------------------------------------------------

    def state(self):
        cuda = self.device.type == "cuda"
        value = {
            "format": CHECKPOINT_FORMAT, "config": self.config.to_dict(), "recipe": self.recipe,
            "datasets": self.datasets, "step": self.step, "nonfinite": self.nonfinite, "precision": self.precision,
            # `model` shares its tensors with `system`, so it costs no space; `aula_voice.export
            # --checkpoint` reads it.
            "model": self.system.model.state_dict(), "system": self.system.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(), "scaler": self.scaler.state_dict(),
            "sampler": self.sampler.state(),
            "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(self.device) if cuda else None,
        }
        if self.critics is not None:
            value.update(
                critics=self.critics.state_dict(),
                critic_optimizer=self.critic_optimizer.state_dict(),
                critic_scheduler=self.critic_scheduler.state_dict(),
                critic_scaler=self.critic_scaler.state_dict(),
            )
        if self.args.own_curves:
            value.update(self.goals.state(), mean=self.mean, own_sampler=self.own_sampler.state())
        if self.prosody_critic is not None:
            value.update(prosody_critic=self.prosody_critic.state_dict(),
                         prosody_optimizer=self.prosody_optimizer.state_dict(),
                         prosody_scaler=self.prosody_scaler.state_dict())
        return value

    def load(self, state):
        if state.get("format") != CHECKPOINT_FORMAT or not same_config(state["config"], self.config):
            raise ValueError("the checkpoint has another format or model configuration")
        switched = state["datasets"] != self.datasets
        if switched and not self.args.switch_data:
            raise ValueError("the checkpoint was trained on other data (to go on with new data: --switch-data)")
        # An option of a removed experiment, at the value that the code still trains, is not a change.
        old = {k: v for k, v in state["recipe"].items() if k not in REMOVED_RECIPE or v != REMOVED_RECIPE[k]}
        changed = sorted(k for k in set(old) | set(self.recipe) if old.get(k) != self.recipe.get(k))
        if changed:
            raise ValueError(f"the recipe changed: {changed}. Start a new run with --init-from")
        self.system.load_state_dict(state["system"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        if self.scaler.is_enabled() and state["scaler"]:
            self.scaler.load_state_dict(state["scaler"])
        if self.critics is not None:
            self.critics.load_state_dict(state["critics"])
            self.critic_optimizer.load_state_dict(state["critic_optimizer"])
            self.critic_scheduler.load_state_dict(state["critic_scheduler"])
            if self.critic_scaler.is_enabled() and state["critic_scaler"]:
                self.critic_scaler.load_state_dict(state["critic_scaler"])
        if self.args.own_curves:
            self.goals.load(state)
            self.own_sampler.load_state(state["own_sampler"])
            self.mean = state["mean"] and {k: v.to(self.device) for k, v in state["mean"].items()}
        if self.prosody_critic is not None:
            self.prosody_critic.load_state_dict(state["prosody_critic"])
            self.prosody_optimizer.load_state_dict(state["prosody_optimizer"])
            if self.prosody_scaler.is_enabled() and state["prosody_scaler"]:
                self.prosody_scaler.load_state_dict(state["prosody_scaler"])
        if switched:
            # The sampler's batches are clip numbers of the old data: the new data starts a new sampler.
            self.log(json.dumps({"switch_data": {"step": state["step"], "from": state["datasets"],
                                                 "to": self.datasets}}))
        else:
            self.sampler.load_state(state["sampler"])
        torch.set_rng_state(state["torch_rng"].cpu())
        if self.device.type == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"].cpu(), self.device)
        self.step, self.nonfinite = state["step"], state["nonfinite"]

    def resume(self, found):
        # The newest first (by name, and `latest.pt` by its step); an older one if the newest cannot be read.
        latest = [p for p in found if p.name == LATEST]
        ordered = [p for p in reversed(found) if p.name != LATEST]
        if latest:
            try:
                state = torch.load(latest[0], map_location="cpu", weights_only=True)
            except Exception as error:  # noqa: BLE001 - a cut or broken file
                self.log(json.dumps({"warning": f"cannot read {LATEST}: {error}"}))
            else:
                newest = int(ordered[0].stem.split("-")[1]) if ordered else -1
                if state["step"] >= newest:
                    self.load(state)
                    self.resumed_from = LATEST
                    return
        for path in ordered:
            try:
                state = torch.load(path, map_location="cpu", weights_only=True)
            except Exception as error:  # noqa: BLE001 - a cut or broken file
                self.log(json.dumps({"warning": f"cannot read {path.name}: {error}"}))
                continue
            self.load(state)
            self.resumed_from = path.name
            return
        raise RuntimeError(f"no readable checkpoint in {self.out}")

    def save(self, keep_copy=False):
        began = time.monotonic()
        path = self.out / f"checkpoint-{self.step:08d}.pt"
        state = self.state()
        atomic_save(state, path)
        for old in checkpoints(self.out)[:-self.args.keep]:
            old.unlink(missing_ok=True)
        if keep_copy:
            # Milestones are never deleted (named apart from the rotating checkpoints). Those of a --sound-part training are the voice
            # alone, to listen to and to release: 40 MB, and 1.1 GB with the critics.
            if self.args.sound_part:
                state = {"model": voice_of(state), **{k: state[k] for k in ("format", "config", "step")}}
            atomic_save(state, self.out / f"milestone-{self.step:08d}.pt")
        return time.monotonic() - began

    # --- one step ------------------------------------------------------------------------------

    def autocast(self):
        if self.precision == "fp32":
            return contextlib.nullcontext()
        return torch.autocast(self.device.type, dtype=torch.bfloat16 if self.precision == "bf16" else torch.float16)

    def finite(self, grad, scaler):
        """With a scaler, a step with inf or NaN gradients is skipped by the scaler. Without one,
        it is skipped here, and too many in a row stop the run."""
        if scaler.is_enabled() or bool(torch.isfinite(grad)):
            return True
        return False

    def _duration_step(self):
        """One step of a timing run: the duration loss only. No critics and no adversarial term."""
        args = self.args
        batch = collate([self.train_set[i] for i in self.sampler.next()], self.device)
        self.optimizer.zero_grad(set_to_none=True)
        with self.autocast():
            loss, metrics, _ = self.system.objective(batch, 0.0)
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        grad = nn.utils.clip_grad_norm_(self.system.trainable(), args.grad_clip)
        if self.finite(grad, self.scaler):
            self.scaler.step(self.optimizer)
            self.nonfinite = 0
        else:
            self.nonfinite += 1
            if self.nonfinite > 20:
                raise FloatingPointError("more than 20 steps in a row with inf or NaN gradients")
        self.scaler.update()
        self.scheduler.step()
        self.step += 1
        values = {k: float(v.detach()) for k, v in metrics.items()}
        return {**values, "loss": float(loss.detach()), "grad_norm": float(grad),
                "frames": int(batch["frame_lengths"].sum()), "utterances": len(batch["frame_lengths"])}

    def _sound_step(self):
        """One step of `--sound-part`: the critics, then the voice, on random crops. No gradient is clipped, as in Vocos.
        Before `--gan-start` only the critics train: they learn this voice first."""
        args, critics, system = self.args, self.critics, self.system
        batch = collate([self.train_set[i] for i in self.sampler.next()], self.device)
        voice_trains = self.step >= args.gan_start
        with torch.set_grad_enabled(voice_trains), self.autocast():
            wave = system.sound(batch)
        fake, real, index = crops(wave, batch["wave"], batch["frame_lengths"] * self.config.hop, args.crop_samples, args.crops)
        mel = self.mel_loss(fake, real)
        loss = vocos_critics.MEL * mel
        metrics = {"mel": mel}
        if args.own_curves and voice_trains:
            mel_push = torch.autograd.grad(loss, wave, retain_graph=True)[0].norm()
            loss = loss + self._hole_losses(batch, wave, fake, real, index, metrics, mel_push)
        if critics is not None:
            self.critic_optimizer.zero_grad(set_to_none=True)
            metrics["discriminator"] = vocos_critics.teach_critics(critics, real, fake, self.autocast,
                                                                   self.critic_scaler.scale)
            self.stop_if_not_finite(metrics)
            self.critic_scaler.unscale_(self.critic_optimizer)
            metrics["critic_grad_norm"] = d_grad = gradient_norm(critics.parameters())
            if self.finite(d_grad, self.critic_scaler):
                self.critic_scaler.step(self.critic_optimizer)
            self.critic_scaler.update()
        if voice_trains:
            self.optimizer.zero_grad(set_to_none=True)
            push = None
            if critics is not None:
                adversarial, features, push = vocos_critics.advise(critics, real, fake, self.autocast, self.scaler.scale)
                metrics.update(adversarial=adversarial, feature_matching=features)
            self.stop_if_not_finite(metrics)
            total = self.scaler.scale(loss)
            if push is not None:   # the gradient of the last term is the push of the critics
                total = total + (fake.float() * push).sum()
                loss = loss + adversarial + features
            total.backward()
            if args.own_curves:
                self._own_pass(metrics, mel_push)
            self.scaler.unscale_(self.optimizer)
            metrics["grad_norm"] = grad = gradient_norm(system.trainable())
            if self.finite(grad, self.scaler):
                self.scaler.step(self.optimizer)
                self.nonfinite = 0
            else:
                self.nonfinite += 1
                if self.nonfinite > 20:
                    raise FloatingPointError("more than 20 steps in a row with inf or NaN gradients")
            self.scaler.update()
        with warnings.catch_warnings():
            # The voice's schedule moves on every step, also while only the critics train.
            warnings.filterwarnings("ignore", message="Detected call of")
            self.scheduler.step()
            if critics is not None:
                self.critic_scheduler.step()
        self.step += 1
        if args.own_curves and voice_trains:
            live = {k: p.detach() for k, p in system.model.named_parameters() if k.partition(".")[0] in ("acoustic_stack", "head")}
            if self.mean is None:
                self.mean = {k: p.clone() for k, p in live.items()}
            keep = min(KEEP_MEAN, (self.step + 1) / (self.step + 11))
            for k, p in live.items():
                self.mean[k].lerp_(p, 1 - keep)
        return {**{k: float(v.detach()) for k, v in metrics.items()}, "loss": float(loss.detach()),
                "frames": int(batch["frame_lengths"].sum()), "utterances": len(batch["frame_lengths"])}

    def _hole_losses(self, batch, wave, fake, real, index, metrics, size):
        """The losses of `aula_voice.holes` on the curves of the recording. `size`: that of the push of the mel loss."""
        voiced = batch["prosody"][..., 1].gather(1, index // self.config.hop).view(fake.shape)
        push = self.goals.push(fake, real, voiced, metrics, "", size, self.step)
        depth = self.goals.depth(fake, real, voiced, metrics, "")
        on = (batch["prosody"][..., 1] > 0.5).float()   # 0 in the padding
        power, goal = (holes.frame_power(x, on.shape[1], self.config.sample_rate) for x in (wave, batch["wave"]))
        metrics["power"] = near = holes.near_power(power, goal, on)
        # The unvoiced sounds too: they have the same weights, so a push on the voiced ones moves them.
        off = (torch.arange(on.shape[1], device=on.device) < batch["frame_lengths"][:, None]) * (1 - on)
        level = sum(self.goals.level(holes.mean_power(power, x), holes.mean_power(goal, x), metrics, name) for x, name in ((on, ""), (off, "unvoiced_")))
        pushed = (fake.float() * push).sum()   # its gradient is the push, and its value is no loss
        return holes.DEPTH * depth + holes.POWER * near + holes.LEVEL * level + pushed - pushed.detach()

    def _own_pass(self, metrics, size):
        """The second pass of a step, on the curves that the voice gives (--own-curves). The lengths are those of the recording, but not the curves, so
        nothing compares point by point with it."""
        goals, hop = self.goals, self.config.hop
        picked = [self.own_clips[i] for i in self.own_sampler.next()]
        batch = collate([self.train_set[i] for i in picked], self.device)
        curves = nn.utils.rnn.pad_sequence([self.own[self.train_set.rows[i]["id"]].float() for i in picked], batch_first=True).to(self.device)
        condition, levels = curves[..., :3], curves[..., 3:]
        with torch.no_grad(), self.autocast():
            states, mask = self.system.sound_states(batch)
            before = self.first.decode(states, condition, mask, levels)
        with self.autocast():
            wave = self.system.model.decode(states, condition, mask, levels)
        fake, real, index = crops(wave, batch["wave"], batch["frame_lengths"] * hop, self.args.crop_samples, self.args.crops)
        both = (condition[..., 1] * batch["prosody"][..., 1]).gather(1, index // hop).view(fake.shape)
        depth = goals.depth(fake, real, both, metrics, "own_")
        # From 5 kHz the goal is the power that the curves ask for. They say nothing below it: there the voice moves as before this training, and the
        # first pass sets its mean.
        on = condition[..., 1] * mask
        power, before, recorded = (holes.frame_power(x, on.shape[1], self.config.sample_rate) for x in (wave, before, batch["wave"]))
        asked = holes.asked_power(levels, self.config.sample_rate)
        low = holes.mean_power(before, on)[:5]
        goal = torch.cat((before[..., :5] * (holes.mean_power(power, on)[:5] / low).detach(), asked), dim=-1)
        metrics["own_power"] = near = holes.near_power(power, goal, on)
        level = goals.level(holes.mean_power(power, on), torch.cat((low, holes.mean_power(asked, on))), metrics, "own_", first=5)
        off = mask * (condition[..., 1] < 0.5) * (batch["prosody"][..., 1] < 0.5)   # the same sounds in the recording
        level = level + goals.level(holes.mean_power(power, off), holes.mean_power(recorded, off), metrics, "own_unvoiced_")
        push = goals.push(fake, real, both, metrics, "own_", size, self.step)
        loss = holes.DEPTH * depth + holes.POWER * near + holes.LEVEL * level + (fake.float() * push).sum()
        self.stop_if_not_finite(metrics)
        self.critic_optimizer.zero_grad(set_to_none=True)
        metrics["own_discriminator"], said = vocos_critics.judge(self.critics, real, fake, self.autocast, self.critic_scaler.scale, self.scaler.scale)
        self.critic_scaler.unscale_(self.critic_optimizer)
        if self.finite(gradient_norm(self.critics.parameters()), self.critic_scaler):
            self.critic_scaler.step(self.critic_optimizer)
        self.critic_scaler.update()
        (self.scaler.scale(loss) + (fake.float() * said).sum()).backward()

    def stop_if_not_finite(self, losses):
        values = {k: float(v.detach()) for k, v in losses.items() if not k.endswith("grad_norm")}
        if not all(map(math.isfinite, values.values())):
            raise FloatingPointError(f"step {self.step}: a loss is not a number: {values}")

    def train_step(self):
        if self.args.parts == "durations":
            return self._duration_step()
        if self.args.sound_part:
            return self._sound_step()
        args, recipe, step = self.args, self.recipe, self.step
        system, critics = self.system, self.critics
        batch = collate([self.train_set[i] for i in self.sampler.next()], self.device)
        weights = recipe["weights"]
        self.optimizer.zero_grad(set_to_none=True)
        probability = teacher_probability(step, args.teacher_hold, args.teacher_ramp, args.teacher_final)
        with self.autocast():
            loss, metrics, auxiliary = system.objective(batch, probability, weights)
        if self.prosody_critic is not None and step >= args.gan_start:
            loss = loss + self.prosody_adversarial(auxiliary, metrics)
        if step >= args.gan_start:
            wave = auxiliary["wave"]
            hop = self.config.hop
            fake, real, index = crops(wave, batch["wave"], batch["frame_lengths"] * hop, args.crop_samples, args.crops)
            self.critic_optimizer.zero_grad(set_to_none=True)
            with self.autocast():
                d_loss = discriminator_loss(critics(real), critics(fake.detach())).float()
            self.critic_scaler.scale(d_loss).backward()
            self.critic_scaler.unscale_(self.critic_optimizer)
            d_grad = nn.utils.clip_grad_norm_(critics.parameters(), 10)
            if self.finite(d_grad, self.critic_scaler):
                self.critic_scaler.step(self.critic_optimizer)
            self.critic_scaler.update()
            critics.requires_grad_(False)
            try:
                with self.autocast():
                    with torch.no_grad():
                        real_features = critics(real)
                    adversarial, matching = generator_gan_loss(real_features, critics(fake))
                gan = adversarial.float() + args.feature_matching * matching.float()
                # tiny-voca: scale the adversarial term so that, inside the windows the critics saw,
                # its gradient is `gan_ratio` times the reconstruction gradient. The loss is scaled
                # for the gradient here, as by the GradScaler, so fp16 does not underflow.
                factor = self.scaler.get_scale() if self.scaler.is_enabled() else 1.0
                reconstruction = torch.autograd.grad(auxiliary["reconstruction"], wave, retain_graph=True)[0]
                adversarial_gradient = torch.autograd.grad(gan * factor, wave, retain_graph=True)[0] / factor
                ramp = min(1.0, (step - args.gan_start + 1) / max(args.gan_ramp, 1))
                scale = (args.gan_ratio * ramp * reconstruction.gather(1, index).norm()
                         / adversarial_gradient.gather(1, index).norm().clamp_min(1e-12))
                scale = torch.nan_to_num(scale, nan=0.0).clamp(max=args.gan_scale_max).detach()
                loss = loss + scale * gan
                metrics.update(discriminator=d_loss, adversarial=adversarial, feature_matching=matching,
                               gan_scale=scale)
                self.scaler.scale(loss).backward()
            finally:
                critics.requires_grad_(True)
        else:
            self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        grad = nn.utils.clip_grad_norm_(self.system.trainable(), args.grad_clip)
        if self.finite(grad, self.scaler):
            self.scaler.step(self.optimizer)
            self.nonfinite = 0
        else:
            self.nonfinite += 1
            if self.nonfinite > 20:
                raise FloatingPointError("more than 20 steps in a row with inf or NaN gradients")
        self.scaler.update()
        with warnings.catch_warnings():
            # The critics' schedule moves on every step, also before the adversarial phase.
            warnings.filterwarnings("ignore", message="Detected call of")
            self.scheduler.step()
            self.critic_scheduler.step()
        self.step += 1
        values = {k: float(v.detach()) for k, v in metrics.items()}
        return {**values, "loss": float(loss.detach()), "grad_norm": float(grad),
                "frames": int(batch["frame_lengths"].sum()), "utterances": len(batch["frame_lengths"])}

    def prosody_adversarial(self, auxiliary, metrics):
        """One step of the prosody critic, then the student's adversarial and feature-matching terms on the
        predicted pitch, at weight `--prosody-critic`."""
        critic, frames, mask = self.prosody_critic, auxiliary["contour_frames"], auxiliary["frame_mask"]
        real, fake = auxiliary["contour_real"], auxiliary["contour_fake"]
        self.prosody_optimizer.zero_grad(set_to_none=True)
        with self.autocast():
            d_loss = discriminator_loss(critic(real, frames, mask), critic(fake.detach(), frames, mask)).float()
        self.prosody_scaler.scale(d_loss).backward()
        self.prosody_scaler.unscale_(self.prosody_optimizer)
        d_grad = nn.utils.clip_grad_norm_(critic.parameters(), 10)
        if self.finite(d_grad, self.prosody_scaler):
            self.prosody_scaler.step(self.prosody_optimizer)
        self.prosody_scaler.update()
        critic.requires_grad_(False)
        try:
            with self.autocast():
                with torch.no_grad():
                    real_features = critic(real, frames, mask)
                adversarial, matching = generator_gan_loss(real_features, critic(fake, frames, mask))
        finally:
            critic.requires_grad_(True)
        metrics.update(prosody_discriminator=d_loss, prosody_adversarial=adversarial, prosody_matching=matching)
        return self.args.prosody_critic * (adversarial.float() + matching.float())

    # --- validation, samples, export check -----------------------------------------------------

    def rng_fork(self):
        """Validation and samples must not move the random state: a resumed run that did not
        validate at the same steps must still see the same random numbers."""
        return torch.random.fork_rng(devices=[self.device] if self.device.type == "cuda" else [],
                                     device_type=self.device.type)

    @torch.no_grad()
    def _validate_durations(self, batch_size):
        system, clips = self.system, self.validation_set
        system.eval()
        order = sorted(self.validation_indices, key=lambda i: clips.lengths[i])
        totals, weight = defaultdict(float), 0
        with self.rng_fork():
            for start in range(0, len(order), batch_size):
                batch = collate([clips[i] for i in order[start:start + batch_size]], self.device)
                size = len(batch["frame_lengths"])
                with self.autocast():
                    _, metrics, _ = system.objective(batch, 0.0, self.recipe["weights"])
                for key in ("duration", "duration_length_ratio", "duration_length_error"):
                    if key in metrics:
                        totals["validation_" + key] += float(metrics[key]) * size
                weight += size
        system.train()
        return {key: value / weight for key, value in totals.items()}

    @torch.no_grad()
    def validate(self, batch_size=8):
        if self.args.parts == "durations":
            return self._validate_durations(batch_size)
        passes = [("teacher_forced", 1.0)]
        if not self.args.sound_part:   # it trains no predictor
            passes.append(("predicted", 0.0))
        system, clips = self.system, self.validation_set
        system.eval()
        order = sorted(self.validation_indices, key=lambda i: clips.lengths[i])
        totals, weight = defaultdict(float), 0
        with self.rng_fork():
            for start in range(0, len(order), batch_size):
                batch = collate([clips[i] for i in order[start:start + batch_size]], self.device)
                size = len(batch["frame_lengths"])
                for name, probability in passes:
                    with self.autocast():
                        _, metrics, _ = system.objective(batch, probability, self.recipe["weights"])
                    for key in ("mel", "stft", "phase"):
                        if key in metrics:
                            totals[f"validation_{name}_{key}"] += float(metrics[key]) * size
                for key in ("duration", "pitch_error_semitones", "pitch_spread_ratio", "pitch_step_ratio", "voicing_accuracy",
                            "duration_length_ratio", "duration_length_error"):
                    if key in metrics:
                        totals["validation_" + key] += float(metrics[key]) * size
                weight += size
        system.train()
        return {key: value / weight for key, value in totals.items()}

    def samples(self):
        """Free-running synthesis of a few validation clips (predicted durations, pitch, voicing
        and energy), as wav files next to Kokoro's."""
        model, clips, c = self.system.model, self.validation_set, self.config
        folder = self.out / "samples" / f"step-{self.step:08d}"
        folder.mkdir(parents=True, exist_ok=True)
        model.eval()
        lengths = []
        with self.rng_fork():
            for i in self.validation_indices[:self.args.samples]:
                item, row = clips[i], clips.rows[i]
                tokens = item["tokens"][None].to(self.device)
                wave, _, durations = model.synthesize(tokens, torch.tensor([tokens.shape[1]], device=self.device),
                                                      torch.tensor([0], device=self.device), speed=item["speed"])
                write_wav(folder / f"{row['id']}.wav", wave[0].float().cpu().numpy(), c.sample_rate)
                reference = self.out / "samples" / f"{row['id']}.kokoro.wav"
                if not reference.exists():
                    write_wav(reference, item["wave"].numpy(), c.sample_rate)
                lengths.append(float(durations.sum()) / max(int(item["durations"].sum()), 1))
        self.system.train()
        return {"samples": str(folder.relative_to(self.out)), "sample_length_ratio": float(np.mean(lengths))}

    def export_check(self):
        """Export to ONNX with `aula_voice.export` and compare with PyTorch on the CPU."""
        import onnxruntime as ort

        from .export import export

        began = time.monotonic()
        model = copy.deepcopy(self.system.model).float().cpu().eval()
        clips = self.validation_set
        worst, lowest, same = 0.0, math.inf, True
        with self.rng_fork(), tempfile.TemporaryDirectory() as folder, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            path = Path(folder) / "student.onnx"
            export(model, path)
            session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            for i in self.validation_indices[:self.args.samples]:
                tokens = clips[i]["tokens"][None]
                audio, durations = session.run(None, {"input_ids": tokens.numpy(), "voice": np.array([0]),
                                                      "speed": np.array([1.0], dtype=np.float32)})
                wave, _, expected = model.synthesize(tokens, torch.tensor([tokens.shape[1]]), torch.tensor([0]))
                same &= bool(np.array_equal(durations, expected.numpy()))
                if audio.shape == tuple(wave.shape):
                    worst = max(worst, float(np.abs(audio - wave.numpy()).max()))
                    lowest = min(lowest, snr_db(wave.numpy(), audio))
                else:
                    worst, lowest = math.inf, -math.inf
        return {"export_durations_equal": same, "export_max_abs_diff": worst, "export_snr_db": lowest,
                "export_pass": same and lowest >= (EXPORT_MIN_SNR_DB_SOURCE if self.config.head == "convnext-src"
                                                   else EXPORT_MIN_SNR_DB),
                "export_seconds": round(time.monotonic() - began, 1)}

    # --- the loop ------------------------------------------------------------------------------

    def write(self, record):
        with (self.out / "metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        self.log(json.dumps(record))

    def run(self):
        args = self.args
        stop = {"signal": None}

        def handle(number, _frame):
            stop["signal"] = signal.Signals(number).name

        previous = {s: signal.signal(s, handle) for s in (signal.SIGTERM, signal.SIGINT)}
        counts = {"inference": sum(p.numel() for p in self.system.model.parameters())}
        if self.critics is not None:
            counts["critics"] = sum(p.numel() for p in self.critics.parameters())
        self.write({"event": "start", "step": self.step, "resumed_from": self.resumed_from,
                    "precision": self.precision, "device": str(self.device), "parameters": counts,
                    "train_clips": len(self.train_set), "validation_clips": len(self.validation_set),
                    "train_hours": sum(self.train_set.lengths) * self.config.hop / self.config.sample_rate / 3600})
        began = last_save = time.monotonic()
        window, window_steps, window_start = defaultdict(float), 0, time.monotonic()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        self.system.train()
        try:
            while self.step < args.steps:
                metrics = self.train_step()
                for key, value in metrics.items():
                    window[key] += value
                window_steps += 1
                step = self.step
                if step % args.log_every == 0 or step == args.steps:
                    if self.device.type == "cuda":
                        torch.cuda.synchronize(self.device)
                    seconds = max(time.monotonic() - window_start, 1e-9)
                    record = {k: (v if k in ("frames", "utterances") else v / window_steps) for k, v in window.items()}
                    record.update(step=step, steps_per_second=window_steps / seconds,
                                  audio_seconds_per_second=window["frames"] * self.config.hop
                                  / self.config.sample_rate / seconds,
                                  learning_rate=self.optimizer.param_groups[0]["lr"])
                    if self.device.type == "cuda":
                        record["max_memory_gb"] = torch.cuda.max_memory_allocated(self.device) / 2**30
                        torch.cuda.reset_peak_memory_stats(self.device)
                    self.write(record)
                    window, window_steps, window_start = defaultdict(float), 0, time.monotonic()
                extra = {}
                if args.eval_every and step % args.eval_every == 0:
                    extra.update(self.validate())
                if args.parts != "durations" and args.sample_every and step % args.sample_every == 0:
                    extra.update(self.samples())
                    if args.export_check:
                        extra.update(self.export_check())
                if extra:
                    self.write({"step": step, **extra})
                    window_start = time.monotonic()
                elapsed = time.monotonic() - began
                timed_out = args.max_minutes and elapsed >= args.max_minutes * 60
                # A milestone: the start of the adversarial phase, and every --milestone-every steps.
                # A timing run has no adversarial phase, so only --milestone-every applies.
                boundary = bool(args.milestone_every and step % args.milestone_every == 0)
                # With --sound-part, the voice is still the one of --init-from at --gan-start.
                if args.parts != "durations" and not args.sound_part:
                    boundary = boundary or step == args.gan_start
                if args.latest_every and step % args.latest_every == 0:
                    began_latest = time.monotonic()
                    atomic_save(self.state(), self.out / LATEST)
                    window_start += time.monotonic() - began_latest
                if (stop["signal"] or timed_out or boundary or step == args.steps
                        or time.monotonic() - last_save >= args.save_minutes * 60):
                    seconds = self.save(keep_copy=boundary)
                    last_save = time.monotonic()
                    self.write({"event": "save", "step": step, "seconds": round(seconds, 2)})
                    window_start += seconds
                if stop["signal"] or timed_out:
                    self.write({"event": "stop", "step": step, "why": stop["signal"] or "max-minutes"})
                    return 1 if stop["signal"] else 0
            return 0
        finally:
            for s, handler in previous.items():
                signal.signal(s, handler)


def parser():
    p = argparse.ArgumentParser(description="Train the student (run 1)")
    p.add_argument("--data", type=Path, required=True, help="A data folder made by aula_voice.data")
    p.add_argument("--out", type=Path, required=True, help="The run folder: checkpoints, metrics.jsonl, samples")
    p.add_argument("--parts", default="full", choices=PARTS,
                   help="full: the whole student (the default; omitted from the recipe and the config). "
                        "durations: the text encoder and the duration predictor only, and the duration loss only "
                        "(issue #165). A head flag is an error with durations")
    p.add_argument("--steps", type=int, default=300000,
                   help="Total steps. No schedule depends on it, so a resumed run may get a larger value and "
                        "continues as if it had been planned that long")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--precision", default="auto", choices=("auto", "bf16", "fp16", "fp32"),
                   help="auto: bf16 on a GPU of compute capability 8 or more, fp16 with a gradient scaler on an "
                        "older GPU, fp32 on the CPU")
    p.add_argument("--no-preload", action="store_true", help="Memory-map the shards instead of reading them first")
    # The recipe (tiny-voca's defaults, unless noted).
    p.add_argument("--batch-frames", type=int, default=12800, help="Padded frames per batch (16 clips of 10 s)")
    p.add_argument("--max-batch", type=int, default=16)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--lr-half-life", type=float, default=100000)
    p.add_argument("--grad-clip", type=float, default=10.0)
    p.add_argument("--weights", type=json.loads, default={}, help='JSON overrides of the loss weights, e.g. \'{"mel": 5}\'')
    p.add_argument("--gan-start", type=int, default=8000, help="The first step of the adversarial phase")
    p.add_argument("--gan-ratio", type=float, default=0.7,
                   help="Adversarial gradient as a fraction of the reconstruction gradient at the waveform")
    p.add_argument("--gan-ramp", type=int, default=3000)
    p.add_argument("--feature-matching", type=float, default=30.0)
    p.add_argument("--gan-scale-max", type=float, default=2000.0)
    p.add_argument("--crop-samples", type=int, default=8192)
    p.add_argument("--crops", type=int, default=2, help="Discriminator windows per utterance")
    p.add_argument("--teacher-hold", type=int, default=3000)
    p.add_argument("--teacher-ramp", type=int, default=7000)
    p.add_argument("--teacher-final", type=float, default=0.0)
    p.add_argument("--freeze-predictors", action="store_true",
                   help="Train only the acoustic stack, the head and the mel head: the text encoder and the duration "
                        "and prosody predictors stay as loaded (issue #120)")
    p.add_argument("--stored-condition", action="store_true",
                   help="The acoustic stack and the head get the set's condition.npy: the student's own prosody that "
                        "Kokoro made the audio with (issue #120, data/ownpitch.py)")
    p.add_argument("--pitch-edge-frames", type=int, default=0,
                   help="Full pitch weight within this many frames of a voicing change (issue #117); 0: off")
    p.add_argument("--seed", type=int, default=20261201)
    p.add_argument("--head", default="convnext", choices=HEADS,
                   help="convnext: the ConvNeXt head alone (runs 1 to 5); convnext-src: the ConvNeXt head with the STFT of a "
                        "harmonic source at F0 as input and its phase as the base (issue #90)")
    p.add_argument("--pitch-labels", default="tracker", choices=PITCH_LABELS,
                   help="tracker (runs 0 to 3: pYIN or RMVPE labels, with tiny-voca's corrections of tracker errors: "
                        "the outlier test and fill of continuous_pitch, the 0.1 weight on untrusted voiced frames, "
                        "and the rule 'a vowel is voiced') or kokoro (run 4, issue #63: Kokoro's own F0 curve from a "
                        "set with Kokoro's F0 curve, with none of these corrections; the unvoiced frames (pauses) "
                        "keep the interpolated fill at weight 0.1, as in all runs), or exact (issue #143: the RMVPE pitch with the "
                        "voicing from the phonemes of a set made with build, used as Kokoro's labels are)")
    p.add_argument("--source-phase", default="seeded", choices=SOURCE_PHASES,
                   help="--head convnext-src: the start phases of the source's harmonics: seeded, a fixed table "
                        "(Config.source_phase; the only choice left)")
    p.add_argument("--source-aperiodic", action="store_true",
                   help="--head convnext-src: add an aperiodic part to the head's output: a level for each bin on the "
                        "STFT of a noise in time (Config.source_aperiodic, issues #101 and #146)")
    p.add_argument("--harmonic-limit", type=float, default=Config.harmonic_limit,
                   help="The band limit of the source, as a fraction of the sample rate (Config.harmonic_limit; "
                        "0.47: 11.3 kHz). Above it, the head convnext-src has no source phase (issue #101)")
    p.add_argument("--source-fade", type=float, default=0.0,
                   help="--head convnext-src with a lowered --harmonic-limit: the soft edge of the source above the "
                        "limit, in octaves (Config.source_fade, issue #138; 0: none). The head sees the source up to "
                        "limit x 2^fade; the output phase is the source's only below the limit")
    p.add_argument("--unvoiced-noise", type=float, default=0.0,
                   help="With --source-aperiodic: in unvoiced frames, the bins above this frequency (Hz) are noise only "
                        "(Config.unvoiced_noise). There the phase loss does not count, and the STFT and mel losses "
                        "compare smoothed levels (losses.NoiseRegion). 0: off")
    p.add_argument("--breath-noise", action="store_true",
                   help="With --unvoiced-noise: all the bins of a breath are noise only (Config.breath_noise, issue #201)")
    p.add_argument("--head-fft", type=int, default=0,
                   help="The size of the head's inverse STFT, a whole number of hops (Config.head_fft, issue #90; "
                        "0: n_fft, 1,200). The hop stays 300")
    p.add_argument("--phase-loss", type=float, default=0.0,
                   help="The weight of a loss on the phase against the teacher's audio: the instantaneous frequency "
                        "and the group delay, weighted by magnitude (losses.PhaseLoss, issue #90; 0: off)")
    p.add_argument("--prosody-critic", type=float, default=0.0,
                   help="The weight of a critic of pitch contours (issue #143): adversarial and feature-matching "
                        "terms on the predicted pitch, from --gan-start. 0: off")
    p.add_argument("--short-windows", action="store_true",
                   help="Add STFT terms at 128/32 and 256/64, a phase term at 256/64 and a critic at 256/64, so the loss "
                        "sees edges of a few ms (issue #143, arm 38). Each new resolution has the weight of one of its kind")
    p.add_argument("--init-from", type=Path, help="Start a new run from the model weights of a checkpoint")
    p.add_argument("--sound-part", action="store_true",
                   help="Train only the acoustic stack and the head of the voice of --init-from, on the labels. The losses are the "
                        "mel loss of Vocos and what the critics of Vocos and BigVGAN v2 say. The critics start from public weights, and "
                        "train alone until --gan-start. The head flags must be those of the voice")
    p.add_argument("--text-part", action="store_true",
                   help="With --sound-part: the tokens, the encoder and the stack that the sound part reads train too")
    p.add_argument("--critic-weights", type=float, nargs=2, metavar=("VOCOS", "BIGVGAN"),
                   help="With --sound-part: the weight of what each set of critics says to the voice")
    p.add_argument("--own-curves", help="With --sound-part: the file of aula_voice.own_curves. The voice also trains on its own curves, and learns holes "
                                        "as deep as those of the recording (aula_voice.holes)")
    p.add_argument("--no-critics", action="store_true",
                   help="With --sound-part, in place of --critic-weights: the mel loss alone. About 3 times as fast")
    p.add_argument("--high-levels", action="store_true",
                   help="With --sound-part: the levels of the highs of the voiced frames are an input (Config.high_levels)")
    p.add_argument("--pops", action="store_true",
                   help="With --sound-part: the highs of the voiced frames get sharp pulses (Config.pops)")
    p.add_argument("--init-critics", action="store_true",
                   help="With --init-from: also load the critics and the auxiliary mel head of the checkpoint. The "
                        "optimizers and the schedules start fresh")
    p.add_argument("--switch-data", action="store_true",
                   help="A resume may read a checkpoint trained on other data (issue #111: a set with more clips). "
                        "All the state goes on (the step, the optimizers, the schedules, the critics), except the "
                        "sampler, which starts again on the new data. The checkpoints after it hold the new data")
    # Saving and logs.
    p.add_argument("--save-minutes", type=float, default=10.0)
    p.add_argument("--keep", type=int, default=2, help="Checkpoints to keep")
    p.add_argument("--latest-every", type=int, default=0,
                   help="Also write latest.pt (over the same file) every N steps (0: off)")
    p.add_argument("--milestone-every", type=int, default=10000,
                   help="Also keep a permanent checkpoint every N steps (0: none)")
    p.add_argument("--max-minutes", type=float, default=0, help="Save and stop after this time (0: no limit)")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--sample-every", type=int, default=10000)
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--validation-size", type=int, default=32)
    p.add_argument("--no-export-check", dest="export_check", action="store_false")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if min(args.steps, args.batch_frames, args.max_batch, args.log_every, args.crops, args.keep) < 1:
        raise SystemExit("steps, batch limits, --log-every, --crops and --keep must be positive")
    if set(args.weights) - set(WEIGHTS):
        raise SystemExit(f"--weights may only change {sorted(WEIGHTS)}")
    trainer = Trainer(args)
    if trainer.step >= args.steps:
        print(json.dumps({"event": "done", "step": trainer.step}))
        return 0
    return trainer.run()


if __name__ == "__main__":
    sys.exit(main())
