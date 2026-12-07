"""Train the student (run 1, step 4 of the plan).

    uv run --frozen python -m aula_voice.train --data <data folder> --out <run folder> --steps 250000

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
and at the end, written to a temporary file and renamed (for Google Drive), the last 2 kept, and a
permanent milestone every `--milestone-every` steps; the run resumes by itself from the last
checkpoint in `--out`, and `--steps` may grow then: no schedule depends on it; validation samples and an ONNX export
check every `--sample-every` steps. `--head-only-mel` is the fallback of the plan: train the head
alone on the mel spectrograms of the real audio, then start the full run with `--init-from`.
`--head source-filter` trains tiny-voca's source-filter head in place of the ConvNeXt head, with all else
the same (run 3, issue #45). `--head harmonic` trains the ConvNeXt head with a pulse-train source at F0
(issue #78). `--head convnext-src` gives that source to the ConvNeXt head as input (issue #90). These heads
have no ONNX export, so the export check is skipped for them.
"""

import argparse
import contextlib
import copy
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

from .config import HEADS, SOURCE_PHASES, SRC_FEATURES, Config
from .export import EXPORTABLE
from .dataset import PITCH_LABELS, BucketSampler, Clips, collate
from .losses import (Discriminators, FrameMel, PhaseLoss, SpectralLoss, discriminator_loss, generator_gan_loss,
                     masked_mean)
from .model import Student

CHECKPOINT_FORMAT = 1
WEIGHTS = {"duration": 1.0, "pitch": 2.0, "pitch_spread": 2.0, "voicing": 1.0, "energy": 1.0, "mel_head": 2.0,
           "stft": 2.0, "mel": 10.0}
SEMITONES = 12 / math.log(2)
# Normalization of the log mel target of the auxiliary mel head (tiny-voca's mel_mean, mel_scale).
MEL_MEAN, MEL_SCALE = -5.0, 5.0
# Settings that may change when a run resumes: they do not change what is trained.
FREE = ("steps", "out", "data", "device", "precision", "save_minutes", "max_minutes", "log_every", "eval_every",
        "sample_every", "samples", "validation_size", "keep", "texts", "hours", "aula", "kokoro_dir", "data_device",
        "no_preload", "init_from", "export_check", "milestone_every", "latest_every", "head", "aperiodic_cap",
        "pitch_labels", "source_phase", "head_fft",
        "src_features", "source_aperiodic", "harmonic_limit", "source_fade", "switch_data")
# `head`, `aperiodic_cap`, `source_phase`, `head_fft`, `source_aperiodic`, `harmonic_limit` and `source_fade` are in the model configuration, which a resume also checks; out
# of the recipe, a run with the default head has the same recipe as before the choice existed.
# Written over every --latest-every steps, next to the rotating checkpoints (a Colab session can stop).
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


def masked_std(value, mask):
    """Standard deviation per row over the masked positions, [B]."""
    count = mask.sum(1).clamp_min(1)
    mean = (value * mask).sum(1) / count
    return (((value - mean[:, None]).square() * mask).sum(1) / count + 1e-8).sqrt()


class TrainingSystem(nn.Module):
    """The student and its training-only parts: the auxiliary mel head, and the mel adapter of the
    head-only fallback."""

    def __init__(self, config, head_only=False, phase_loss=0.0, head_own_condition=False, pitch_edge_frames=0, stored_condition=False,
                 freeze_predictors=False):
        super().__init__()
        # The weight of the phase loss (`--phase-loss`, issue #90); 0: off.
        self.phase_loss = phase_loss
        # The head gets the same prosody as the acoustic stack (issue #117): the model's own hard prosody in a
        # step that is not teacher-forced, as at inference (Student.decode). Off: the head always gets the labels.
        self.head_own_condition = head_own_condition
        # Full pitch weight within this many frames of a change of the voicing label (issue #117): the predicted
        # pitch must not dip at the edges of a voiced stretch. 0: the interpolated pitch there counts at 0.1.
        self.pitch_edge_frames = pitch_edge_frames
        # Issue #120: the acoustic stack and the head get the set's stored condition (the student's own hard
        # prosody, the one Kokoro made the audio with: data/ownpitch.py) in every step.
        self.stored_condition = stored_condition
        # Issue #120: the text encoder and the predictors do not change, so the model's prosody stays the one that
        # the set's audio was made on. Only the acoustic stack, the head and the mel head train.
        self.freeze_predictors = freeze_predictors
        self.phase = PhaseLoss()
        self.model = Student(config)
        self.mel_head = nn.Linear(config.channels, config.n_mels)
        self.spectral = SpectralLoss(config.sample_rate)
        self.frame_mel = FrameMel(config.sample_rate, config.hop, config.n_fft, config.n_mels)
        self.head_only = head_only
        if head_only:
            self.mel_adapter = nn.Linear(config.n_mels, config.channels)

    def trainable(self):
        if self.head_only:
            return [*self.model.head.parameters(), *self.mel_adapter.parameters()]
        if self.freeze_predictors:
            return [p for name, p in self.named_parameters() if not name.startswith(FROZEN)]
        return [p for name, p in self.named_parameters()]

    def objective(self, batch, teacher_probability, weights=WEIGHTS):
        """Loss on whole utterances. Returns ``(loss, terms, auxiliary)``."""
        if self.head_only:
            return self.head_objective(batch, weights)
        m, c = self.model, self.model.config
        hidden, token_mask = m.encode(batch["tokens"], batch["token_lengths"], batch["speakers"])
        output = m.duration(hidden, token_mask)[..., 0].float()
        # The predictor learns the durations at speed 1: at inference the speed only divides them
        # (model.predict_durations). A clip made at speed 0.9 has durations of about d / 0.9, so its
        # target is d x 0.9. The frames below still use the real durations of the clip.
        speeds = batch["speeds"][:, None].float()
        duration = masked_mean((output - torch.log1p(batch["durations"].float() * speeds)).square(), token_mask)
        frames, frame_mask, lengths, owner = m.expand(hidden, batch["durations"], token_mask, batch["speakers"])
        if not torch.equal(lengths, batch["frame_lengths"]):
            raise ValueError("durations do not sum to the frame count")
        prosody_hidden, prediction = m.predict_prosody(frames, frame_mask)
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
        wave = m.head(acoustic, condition if self.head_own_condition or self.stored_condition else target, frame_mask)
        stft, mel = self.spectral(wave, batch["wave"], lengths * c.hop)
        terms = dict(duration=duration, pitch=pitch, pitch_spread=pitch_spread, voicing=voicing, energy=energy,
                     mel_head=mel_head, stft=stft, mel=mel)
        loss = sum(weights[name] * value for name, value in terms.items())
        if self.phase_loss:
            # Not in `reconstruction`: the adversarial scale stays as without the phase loss.
            phase_if, phase_gd = self.phase(wave, batch["wave"], lengths * c.hop)
            terms.update(phase=(phase_if + phase_gd) / 2, phase_if=phase_if, phase_gd=phase_gd)
            loss = loss + self.phase_loss * terms["phase"]
        with torch.no_grad():
            predicted_frames = m.predict_durations(hidden, token_mask, speeds).sum(1)
            terms.update(
                base_loss=loss.detach(), teacher_fraction=teacher.float().mean(),
                pitch_error_semitones=SEMITONES * masked_mean((prediction[..., 0] - target[..., 0]).abs(), sung),
                pitch_spread_ratio=masked_mean(predicted_spread / recorded_spread.clamp_min(1e-3), enough),
                voicing_accuracy=masked_mean(((prediction[..., 1] > 0) == target[..., 1].bool()).float(), frame_mask),
                duration_length_ratio=(predicted_frames / lengths).mean(),
                duration_length_error=((predicted_frames - lengths).abs() / lengths).mean())
        return loss, terms, {"wave": wave, "reconstruction": weights["stft"] * stft + weights["mel"] * mel}

    def head_objective(self, batch, weights):
        """The fallback: the head alone, on the mel spectrogram of the real audio and the recorded
        pitch, voicing and energy."""
        c = self.model.config
        lengths = batch["frame_lengths"]
        frame_mask = torch.arange(int(lengths.max()), device=lengths.device)[None] < lengths[:, None]
        mel = (self.frame_mel(batch["wave"], frame_mask.shape[1]) - MEL_MEAN) / MEL_SCALE
        hidden = self.mel_adapter(mel) * frame_mask[..., None]
        wave = self.model.head(hidden, batch["prosody"], frame_mask)
        stft, mel_loss = self.spectral(wave, batch["wave"], lengths * c.hop)
        terms = dict(stft=stft, mel=mel_loss)
        loss = sum(weights[name] * value for name, value in terms.items())
        return loss, terms, {"wave": wave, "reconstruction": loss}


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
    write (a stopped Colab session, a Google Drive mount) never leaves a broken file at `path`."""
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


def duration_labels(data) -> str:
    """The kind of duration labels of a set (Config.duration_labels): "own-sound" when the set was made
    by `aula_voice.data durfix` (issue #81), else "kokoro"."""
    manifest = Path(data) / "manifest.json"
    if not manifest.is_file():
        return "kokoro"
    return "own-sound" if "durations" in json.loads(manifest.read_text())["settings"] else "kokoro"



def load_matching(model, weights):
    """Load the weights of a checkpoint into `model`, except the head's weights whose shape changed (a new
    Config.head_fft changes the number of bins, issue #122): those keep their new initial values. Any other
    difference is an error. Returns the names of the weights that start fresh."""
    own = model.state_dict()
    fresh = sorted(k for k, v in own.items() if k in weights and weights[k].shape != v.shape)
    wrong = [k for k in fresh if not k.startswith("head.")]
    if wrong or set(own) != set(weights):
        raise ValueError(f"the checkpoint does not fit the model: {wrong or sorted(set(own) ^ set(weights))}")
    model.load_state_dict({k: v for k, v in weights.items() if k not in fresh}, strict=False)
    return fresh

class Trainer:
    def __init__(self, args, log=print):
        self.args, self.log = args, log
        if args.harmonic_limit != Config.harmonic_limit and args.head == "convnext":
            raise ValueError("--harmonic-limit is for the heads with a source, not for the head convnext")
        self.config = c = Config(head=args.head, aperiodic_cap=args.aperiodic_cap, source_phase=args.source_phase,
                                 head_fft=args.head_fft, src_features=args.src_features,
                                 source_aperiodic=args.source_aperiodic, harmonic_limit=args.harmonic_limit,
                                 source_fade=args.source_fade,
                                 voiced_vowels=args.pitch_labels == "tracker",
                                 duration_labels=duration_labels(args.data))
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
        self.system = TrainingSystem(c, head_only=args.head_only_mel, phase_loss=args.phase_loss,
                                     head_own_condition=args.head_own_condition,
                                     pitch_edge_frames=args.pitch_edge_frames,
                                     stored_condition=args.stored_condition,
                                     freeze_predictors=args.freeze_predictors).to(self.device)
        self.critics = Discriminators().to(self.device)
        betas = (0.8, 0.99)
        self.optimizer = torch.optim.AdamW(self.system.trainable(), lr=args.learning_rate, betas=betas,
                                           weight_decay=0.01)
        self.critic_optimizer = torch.optim.AdamW(self.critics.parameters(), lr=args.learning_rate, betas=betas,
                                                  weight_decay=0.0)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda s: learning_rate(s, args.warmup, args.lr_half_life))
        self.critic_scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.critic_optimizer, lambda s: learning_rate(s, 1, args.lr_half_life))
        fp16 = self.precision == "fp16"
        self.scaler = torch.amp.GradScaler(self.device.type, enabled=fp16)
        self.critic_scaler = torch.amp.GradScaler(self.device.type, enabled=fp16)
        self.sampler = BucketSampler(self.train_set.lengths, args.batch_frames, args.max_batch, args.seed)
        self.recipe = {k: v for k, v in vars(args).items() if k not in FREE}
        self.recipe["weights"] = {**WEIGHTS, **{k: float(v) for k, v in args.weights.items()}}
        if not args.phase_loss:   # written only when on: the recipes of older runs stay as they were
            del self.recipe["phase_loss"]
        for name in ("pitch_edge_frames", "head_own_condition", "stored_condition", "freeze_predictors"):   # the same: written only when on
            if not self.recipe.get(name):
                self.recipe.pop(name, None)
        self.datasets = [self.train_set.fingerprint, self.validation_set.fingerprint]
        self.step, self.nonfinite = 0, 0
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
            fresh = load_matching(self.system.model, state["model"])
            self.log(json.dumps({"init_from": str(args.init_from), "step": state.get("step"), "fresh": fresh}))

    # --- checkpoints ---------------------------------------------------------------------------

    def state(self):
        cuda = self.device.type == "cuda"
        return {
            "format": CHECKPOINT_FORMAT, "config": self.config.to_dict(), "recipe": self.recipe,
            "datasets": self.datasets, "step": self.step, "nonfinite": self.nonfinite, "precision": self.precision,
            # `model` shares its tensors with `system`, so it costs no space; `aula_voice.export
            # --checkpoint` reads it.
            "model": self.system.model.state_dict(), "system": self.system.state_dict(),
            "critics": self.critics.state_dict(), "optimizer": self.optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(), "scheduler": self.scheduler.state_dict(),
            "critic_scheduler": self.critic_scheduler.state_dict(), "scaler": self.scaler.state_dict(),
            "critic_scaler": self.critic_scaler.state_dict(), "sampler": self.sampler.state(),
            "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(self.device) if cuda else None,
        }

    def load(self, state):
        if state.get("format") != CHECKPOINT_FORMAT or state["config"] != self.config.to_dict():
            raise ValueError("the checkpoint has another format or model configuration")
        switched = state["datasets"] != self.datasets
        if switched and not self.args.switch_data:
            raise ValueError("the checkpoint was trained on other data (to go on with new data: --switch-data)")
        changed = sorted(k for k in set(state["recipe"]) | set(self.recipe)
                         if state["recipe"].get(k) != self.recipe.get(k))
        if changed:
            raise ValueError(f"the recipe changed: {changed}. Start a new run with --init-from")
        self.system.load_state_dict(state["system"])
        self.critics.load_state_dict(state["critics"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.critic_optimizer.load_state_dict(state["critic_optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.critic_scheduler.load_state_dict(state["critic_scheduler"])
        for scaler, key in ((self.scaler, "scaler"), (self.critic_scaler, "critic_scaler")):
            if scaler.is_enabled() and state[key]:
                scaler.load_state_dict(state[key])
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
            # Milestones are never deleted (named apart from the rotating checkpoints).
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

    def train_step(self):
        args, recipe, step = self.args, self.recipe, self.step
        system, critics = self.system, self.critics
        batch = collate([self.train_set[i] for i in self.sampler.next()], self.device)
        weights = recipe["weights"]
        self.optimizer.zero_grad(set_to_none=True)
        probability = teacher_probability(step, args.teacher_hold, args.teacher_ramp, args.teacher_final)
        with self.autocast():
            loss, metrics, auxiliary = system.objective(batch, probability, weights)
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

    # --- validation, samples, export check -----------------------------------------------------

    def rng_fork(self):
        """Validation and samples must not move the random state: a resumed run that did not
        validate at the same steps must still see the same random numbers."""
        return torch.random.fork_rng(devices=[self.device] if self.device.type == "cuda" else [],
                                     device_type=self.device.type)

    @torch.no_grad()
    def validate(self, batch_size=8):
        system, clips = self.system, self.validation_set
        system.eval()
        order = sorted(self.validation_indices, key=lambda i: clips.lengths[i])
        totals, weight = defaultdict(float), 0
        with self.rng_fork():
            for start in range(0, len(order), batch_size):
                batch = collate([clips[i] for i in order[start:start + batch_size]], self.device)
                size = len(batch["frame_lengths"])
                for name, probability in (("teacher_forced", 1.0), ("predicted", 0.0)):
                    with self.autocast():
                        _, metrics, _ = system.objective(batch, probability, self.recipe["weights"])
                    for key in ("mel", "stft", "phase"):
                        if key in metrics:
                            totals[f"validation_{name}_{key}"] += float(metrics[key]) * size
                for key in ("duration", "pitch_error_semitones", "pitch_spread_ratio", "voicing_accuracy",
                            "duration_length_ratio", "duration_length_error"):
                    if key in metrics:
                        totals["validation_" + key] += float(metrics[key]) * size
                weight += size
        system.train()
        return {key: value / weight for key, value in totals.items()}

    def samples(self):
        """Free-running synthesis of a few validation clips (predicted durations, pitch, voicing
        and energy), as wav files next to Kokoro's."""
        if self.system.head_only:
            return {}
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
        model.train()
        return {"samples": str(folder.relative_to(self.out)), "sample_length_ratio": float(np.mean(lengths))}

    def export_check(self):
        """Export to ONNX with `aula_voice.export` and compare with PyTorch on the CPU."""
        if self.system.head_only or self.config.head not in EXPORTABLE:
            return {}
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
        counts = {"inference": sum(p.numel() for p in self.system.model.parameters()),
                  "critics": sum(p.numel() for p in self.critics.parameters())}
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
                if args.sample_every and step % args.sample_every == 0:
                    extra.update(self.samples())
                    if args.export_check:
                        extra.update(self.export_check())
                if extra:
                    self.write({"step": step, **extra})
                    window_start = time.monotonic()
                elapsed = time.monotonic() - began
                timed_out = args.max_minutes and elapsed >= args.max_minutes * 60
                # A milestone: the start of the adversarial phase, and every --milestone-every steps.
                boundary = step == args.gan_start or bool(args.milestone_every and step % args.milestone_every == 0)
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
    p.add_argument("--steps", type=int, default=300000,
                   help="Total steps. No schedule depends on it, so a resumed run may get a larger value and "
                        "continues as if it had been planned that long")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--precision", default="auto", choices=("auto", "bf16", "fp16", "fp32"),
                   help="auto: bf16 on a GPU of compute capability 8 or more, fp16 with a gradient scaler on an "
                        "older GPU, fp32 on the CPU")
    # The data on demand (data/build.py `ensure`): made first if --texts is given.
    p.add_argument("--texts", type=Path, help="Text list: make the missing shards in --data before training")
    p.add_argument("--hours", type=float, default=25.0)
    p.add_argument("--aula", type=Path, help="An aula checkout (the test set), with --texts")
    p.add_argument("--kokoro-dir", type=Path, default=Path("data/kokoro"))
    p.add_argument("--data-device", default="cuda")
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
    p.add_argument("--head-own-condition", action="store_true",
                   help="The head gets the model's own hard prosody in steps that are not teacher-forced, as at "
                        "inference; without it the head always gets the labels (issue #117)")
    p.add_argument("--seed", type=int, default=20261201)
    p.add_argument("--head", default="convnext", choices=HEADS,
                   help="convnext: the head of docs/model.md; source-filter: tiny-voca's head (run 3, issue #45); "
                        "harmonic: the ConvNeXt head with a pulse-train source at F0 (issue #78); convnext-src: the "
                        "ConvNeXt head with that source's STFT as input and its phase as the base (issue #90)")
    p.add_argument("--aperiodic-cap", type=float, default=0.0,
                   help="--head harmonic: in voiced frames, limit the aperiodic part of each bin to this x the "
                        "level of the source (Config.aperiodic_cap; 0: no limit)")
    p.add_argument("--pitch-labels", default="tracker", choices=PITCH_LABELS,
                   help="tracker (runs 0 to 3: pYIN or RMVPE labels, with tiny-voca's corrections of tracker errors: "
                        "the outlier test and fill of continuous_pitch, the 0.1 weight on untrusted voiced frames, "
                        "and the rule 'a vowel is voiced') or kokoro (run 4, issue #63: Kokoro's own F0 curve from a "
                        "set made with --pitch-tracker kokoro, with none of these corrections; the unvoiced frames (pauses) "
                        "keep the interpolated fill at weight 0.1, as in all runs), or exact (issue #143: the RMVPE pitch with the "
                        "voicing from the phonemes of a set made with build --teacher ming, used as Kokoro's labels are)")
    p.add_argument("--source-phase", default="pulse", choices=SOURCE_PHASES,
                   help="--head harmonic or convnext-src: the start phases of the source's harmonics: pulse (all 0) or seeded "
                        "(a fixed table, Config.source_phase)")
    p.add_argument("--src-features", default="phase", choices=SRC_FEATURES,
                   help="--head convnext-src: the source features of the trunk: phase (arm 14: the cosine and sine "
                        "of the source phase) or stable (of its phase step from frame to frame, issue #99)")
    p.add_argument("--source-aperiodic", action="store_true",
                   help="--head convnext-src: add an aperiodic part with a fixed phase table to the head's output "
                        "(Config.source_aperiodic, issue #101)")
    p.add_argument("--harmonic-limit", type=float, default=Config.harmonic_limit,
                   help="The band limit of the source, as a fraction of the sample rate (Config.harmonic_limit; "
                        "0.47: 11.3 kHz). Above it, the head convnext-src has no source phase (issue #101)")
    p.add_argument("--source-fade", type=float, default=0.0,
                   help="--head convnext-src with a lowered --harmonic-limit: the soft edge of the source above the "
                        "limit, in octaves (Config.source_fade, issue #138; 0: none). The head sees the source up to "
                        "limit x 2^fade; the output phase is the source's only below the limit")
    p.add_argument("--head-fft", type=int, default=0,
                   help="The size of the head's inverse STFT, a whole number of hops (Config.head_fft, issue #90; "
                        "0: n_fft, 1,200). The hop stays 300")
    p.add_argument("--phase-loss", type=float, default=0.0,
                   help="The weight of a loss on the phase against the teacher's audio: the instantaneous frequency "
                        "and the group delay, weighted by magnitude (losses.PhaseLoss, issue #90; 0: off)")
    p.add_argument("--head-only-mel", action="store_true",
                   help="The fallback: train the head alone on the mel spectrograms of the real audio")
    p.add_argument("--init-from", type=Path, help="Start a new run from the model weights of a checkpoint")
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
    if args.texts:
        if not args.aula:
            raise SystemExit("--texts needs --aula (the test set)")
        from .data.build import ensure

        ensure(args.data, args.texts, args.hours, args.aula, kokoro_dir=args.kokoro_dir, device=args.data_device)
    trainer = Trainer(args)
    if trainer.step >= args.steps:
        print(json.dumps({"event": "done", "step": trainer.step}))
        return 0
    return trainer.run()


if __name__ == "__main__":
    sys.exit(main())
