"""Speech samples that change one part of the model at a time (issue #64).

    uv run --frozen python -m aula_voice.samples [OUT] [--curves FILE] [--aula CLONE] [--run2 CHECKPOINT]

The student makes speech in steps. Its text encoder gives a duration to each token. Its first
frame transformer predicts three curves for each frame: the pitch, the voicing and the energy.
Its head makes the waveform from the frames and these curves. A sample runs all steps with the
predicted values, and changes one of them before the head: the durations, the pitch, the voicing
or the energy. Each sample is one WAV file (16 bit, 24 kHz) in OUT, with a JSON file of its curves.
`manifest.json` has the checkpoint, the sentences and the SHA-256 of each file.

The model has no noise input, so each run gives the same files on one machine: the same
checkpoint, the same PyTorch, the same thread count (the script uses one thread). The checkpoint is
the pinned run 6 release (`RELEASE`, v0.2.0 / arm 23 / convnext-src), downloaded into `exports/`
when it is missing. Kokoro and the two pitch trackers (pYIN and RMVPE) make the teacher sample:
Kokoro's files come from `data/kokoro`.

The files in OUT are not committed (`exports/` is ignored). `--curves FILE` also writes the curves
of all samples as one small JSON file for the video project (`video/`): that is data, not audio.

The sentences are not from the test set (aula's `projects/`, `testset.py`). With `--aula CLONE`, the
script refuses a sentence that is too close to one of them.
"""

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import Config
from .data.pins import fetch, file_sha256
from .text import PAD

ROOT = Path(__file__).resolve().parents[2]
VERSION = 1
CONFIG = Config()
SAMPLE_RATE = CONFIG.sample_rate
HOP = CONFIG.hop

# Run 6 arm 23 at step 50,000 (aula's pin, release v0.2.0): fp32 weights and settings.
RELEASE = {
    "tag": "v0.2.0",
    "url": "https://github.com/lucasavila00/aula-voice/releases/download/v0.2.0/",
    "files": {
        "model.safetensors": "03bdd37a34c50ec7a9b0668bdeb22ec8db0c42eb430a1c49bbdc9c09d4a7c91d",
        "config.json": "340eefd2b52b2b3579ff9305414b614cd59437af92952d7815b1dc136e93680d",
    },
}

# None of these is a sentence of aula's `projects/`.
SENTENCES = {
    "main": "She keeps the fresh bread on the top shelf.",
    "end": "The train comes at six.",
    "teacher": "We walked along the river until it got dark.",
}

# The size of each edit.
FALL_SEMITONES = -6.0
RISE_SEMITONES = 8.0
END_FRAMES = 32  # the last voiced frames that a fall or a rise covers (0.4 s)
OCTAVE = 12.0
# The model starts each sentence with a pause token of about 0.35 s. A sample keeps this much of it.
LEAD_FRAMES = 4


@dataclass
class Plan:
    """What the model has decided for one sentence, before its head: one row for each frame."""

    ids: list
    phonemes: list  # the symbol of each token, without the pads
    durations: np.ndarray  # [tokens] frames of 300 samples, the pads included
    owner: np.ndarray  # [frames] the token that each frame belongs to
    hidden: object  # the hidden state of frame transformer A [1, frames, channels]
    pitch: np.ndarray  # log(F0 / 200 Hz)
    voiced: np.ndarray  # 0 or 1
    energy: np.ndarray  # the model's log energy

    @property
    def voiced_on(self):
        return self.voiced > 0.5


def release_dir(directory: Path = ROOT / "exports" / RELEASE["tag"]) -> Path:
    """The pinned release files in `directory`, downloaded and checked."""
    for name, sha in RELEASE["files"].items():
        fetch(RELEASE["url"] + name, directory / name, sha)
    return directory


def tokens(texts: dict[str, str]) -> dict[str, dict]:
    """Kokoro's phonemes and token ids of each text, from aula's text code. One batch for each."""
    from .aula_text import token_batches
    from .text import VOCAB

    out = {}
    for name, batches in zip(texts, token_batches(list(texts.values()))):
        if len(batches) != 1:
            raise ValueError(f"{name!r} is not one batch of tokens")
        batch = batches[0]
        symbols = [p for p in batch["phonemes"] if p in VOCAB]
        if len(symbols) != len(batch["ids"]):
            raise ValueError(f"{name!r}: the phonemes and the token ids do not match")
        out[name] = {"ids": batch["ids"], "phonemes": symbols}
    return out


def plan(model, batch, durations=None) -> Plan:
    """The durations, then the curves, of one sentence: the same steps as `Student.synthesize`. With
    `durations` (frames for each token, the pads included), those are used, not the predicted."""
    import torch

    with torch.inference_mode():
        tensor = torch.tensor([[PAD, *batch["ids"], PAD]])
        lengths, speakers = torch.tensor([tensor.shape[1]]), torch.tensor([0])
        hidden, mask = model.encode(tensor, lengths, speakers)
        used = model.predict_durations(hidden, mask) if durations is None else torch.tensor([list(durations)])
        frames, frame_mask, _, owner = model.expand(hidden, used, mask, speakers)
        prosody_hidden, prosody = model.predict_prosody(frames, frame_mask)
        # A vowel is voiced: the rule of `Student.synthesize`.
        vowel = model.vowel_tokens[tensor].gather(1, owner) & frame_mask
        voiced = torch.where(vowel, prosody[..., 1].clamp_min(2.0), prosody[..., 1])
        condition = model.hard_prosody(torch.cat((prosody[..., :1], voiced[..., None], prosody[..., 2:]), dim=-1))
    return Plan(
        ids=list(batch["ids"]),
        phonemes=list(batch["phonemes"]),
        durations=used[0].numpy(),
        owner=owner[0].numpy(),
        hidden=prosody_hidden,
        pitch=condition[0, :, 0].numpy(),
        voiced=condition[0, :, 1].numpy(),
        energy=condition[0, :, 2].numpy(),
    )


def speak(model, p: Plan, pitch=None, voiced=None, energy=None):
    """The audio (float32) from the plan with the head. A curve that is given takes the place of the
    model's own one."""
    import torch

    with torch.inference_mode():
        rows = (p.pitch if pitch is None else pitch, p.voiced if voiced is None else voiced,
                p.energy if energy is None else energy)
        condition = torch.tensor(np.stack(rows, axis=-1), dtype=torch.float32)[None]
        mask = torch.ones(condition.shape[:2], dtype=torch.bool)
        return model.decode(p.hidden, condition, mask)[0].float().numpy()


# --- the edits: each one changes one curve (or the durations) --------------------------------------


def equal_durations(durations):
    """The same total length. The two pads keep their length, and every token between them gets the same
    length (the remainder goes to the first of them)."""
    first, last, middle = int(durations[0]), int(durations[-1]), len(durations) - 2
    base, rest = divmod(int(np.sum(durations)) - first - last, middle)
    return np.array([first, *(base + (i < rest) for i in range(middle)), last], dtype=np.int64)


def flat_pitch(p: Plan):
    """One pitch on all voiced frames: the mean of the predicted pitch."""
    return np.where(p.voiced_on, p.pitch[p.voiced_on].mean(), p.pitch).astype(np.float32)


def shifted_pitch(p: Plan, semitones):
    return np.where(p.voiced_on, p.pitch + semitones * math.log(2) / 12, p.pitch).astype(np.float32)


def end_pitch(p: Plan, semitones, count=END_FRAMES):
    """The pitch with a linear change of `semitones` over the last `count` voiced frames, from nothing
    to the full change on the last voiced frame."""
    last = np.flatnonzero(p.voiced_on)[-count:]
    out = p.pitch.copy()
    out[last] += np.linspace(0.0, 1.0, len(last) + 1)[1:] * semitones * math.log(2) / 12
    return out.astype(np.float32)


def flat_energy(p: Plan):
    """One energy on all voiced frames: the median of the voiced frames."""
    return np.where(p.voiced_on, np.median(p.energy[p.voiced_on]), p.energy).astype(np.float32)


# --- the data of a sample --------------------------------------------------------------------------


def hz(pitch, voiced):
    """Hz for each frame, None where the frame is not voiced."""
    value = CONFIG.pitch_reference_hz * np.exp(np.clip(pitch, -2.0, 1.5))  # the clamp of `hard_prosody`
    return [round(float(h), 1) if v > 0.5 else None for h, v in zip(value, voiced)]


def mel(audio):
    import librosa

    spectrum = librosa.feature.melspectrogram(y=audio, sr=SAMPLE_RATE, n_fft=CONFIG.n_fft, hop_length=HOP,
                                              n_mels=CONFIG.n_mels)
    return np.log(spectrum + 1e-5)


def mel_distance(audio, reference):
    """The mean absolute difference of the log mel spectrograms of two clips: how far a sample is from
    the unchanged one. The model's own error on its validation set is about 0.17 (the model card)."""
    a, b = mel(audio), mel(reference)
    size = min(a.shape[1], b.shape[1])
    return round(float(np.abs(a[:, :size] - b[:, :size]).mean()), 3)


def peaks(audio):
    """The largest absolute value of the audio in each frame, rounded: the outline of the wave."""
    frames = len(audio) // HOP
    return [round(float(v), 2) for v in np.abs(np.asarray(audio[:frames * HOP]).reshape(frames, HOP)).max(axis=1)]


def sample(p: Plan, audio, what, pitch=None, voiced=None, energy=None):
    """One student sample, cut to start `LEAD_FRAMES` frames before the first token: the audio and its data.
    Frame t of each list is the sound of samples [300 t, 300 t + 300) of the audio."""
    pitch = p.pitch if pitch is None else pitch
    voiced = p.voiced if voiced is None else voiced
    energy = p.energy if energy is None else energy
    cut = max(0, int(p.durations[0]) - LEAD_FRAMES)
    tokens, start = [], 0
    for symbol, length in zip([None, *p.phonemes, None], p.durations.tolist()):
        tokens.append({"symbol": symbol, "start": start - cut, "frames": int(length)})
        start += int(length)
    tokens[0].update(start=0, frames=int(p.durations[0]) - cut)
    data = {
        "what": what,
        "hz": hz(pitch, voiced)[cut:],
        "voiced": [int(v > 0.5) for v in voiced][cut:],
        "energy": [round(float(e), 2) for e in energy][cut:],
        "tokens": tokens,
    }
    audio = audio[cut * HOP:]
    data["peak"] = peaks(audio)
    return audio, data


def student_samples(model, batch):
    """The student's samples of `main`: {name: (audio, data)}. Each changes one part of "plain"."""
    base = plan(model, batch)
    plain = speak(model, base)
    out = {"plain": sample(base, plain, "Nothing changes: the model's own durations, pitch, voicing and energy.")}

    def add(name, what, p=base, **edits):
        audio = speak(model, p, **edits)
        out[name] = sample(p, audio, what, **edits)
        if p is base:  # with other durations, the frames do not line up
            out[name][1]["mel_distance"] = mel_distance(audio, plain)

    add("durations-equal", "Every token has the same length, and the pads keep theirs. The total length stays the same.",
        p=plan(model, batch, equal_durations(base.durations)))
    add("pitch-flat", "One pitch on all voiced frames: the mean of the predicted pitch.", pitch=flat_pitch(base))
    add("pitch-octave-up", "The pitch is one octave higher on all voiced frames.", pitch=shifted_pitch(base, OCTAVE))
    add("pitch-octave-down", "The pitch is one octave lower on all voiced frames.", pitch=shifted_pitch(base, -OCTAVE))
    # On convnext-src the source ignores voiced (pitch only); the override still reaches
    # prosody_projection and the trunk, so the wave moves a little (mel ≈ 0.10 on v0.2.0).
    add("voicing-all", "All frames are voiced, also the consonants and the pauses.", voiced=np.ones_like(base.voiced))
    add("voicing-none", "No frame is voiced.", voiced=np.zeros_like(base.voiced))
    add("energy-flat", "One energy on all voiced frames: the median of their predicted energy.",
        energy=flat_energy(base))
    return out


def end_samples(model, batch):
    """The same words with the predicted pitch, with a fall at the end and with a rise at the end."""
    base = plan(model, batch)
    plain = speak(model, base)
    out = {"plain": sample(base, plain, "Nothing changes.")}
    for name, semitones, what in (
        ("fall", FALL_SEMITONES, "The pitch falls by six semitones over the last 0.4 seconds of voice: a statement."),
        ("rise", RISE_SEMITONES, "The pitch rises by eight semitones over the last 0.4 seconds of voice: a question."),
    ):
        pitch = end_pitch(base, semitones)
        audio = speak(model, base, pitch=pitch)
        out[name] = sample(base, audio, what, pitch=pitch)
        out[name][1]["mel_distance"] = mel_distance(audio, plain)
    return out


def teacher_samples(model, batch, kokoro_dir, rmvpe_dir, run2=None):
    """Kokoro, the pinned student and (with a checkpoint) an older student on one sentence, plus the
    pitch labels of Kokoro's audio: Kokoro's own F0 curve, and the trackers pYIN and RMVPE."""
    import torch

    from .data import prosody
    from .data.kokoro import Kokoro
    from .data.rmvpe import Rmvpe
    from .listen import student_from_checkpoint

    kokoro = Kokoro(Path(kokoro_dir), "cpu", f0=True)
    audio, kokoro_frames = kokoro(batch["ids"], 1.0)
    f0 = kokoro.last_f0
    padded = prosody.pad_to_frames(audio, len(f0), CONFIG)
    pyin_f0, pyin_voiced = prosody.pyin(padded, len(f0), CONFIG)
    rmvpe_f0, rmvpe_voiced = Rmvpe(Path(rmvpe_dir), "cpu").f0(audio, len(f0))

    def line(curve, voiced):
        return [round(float(h), 1) if v else None for h, v in zip(curve, voiced)]

    # Kokoro's durations are in frames of 600 samples; the student's frames are 300.
    durations = [int(d) * 2 for d in kokoro_frames]
    cut = max(0, durations[0] - LEAD_FRAMES)
    tokens, start = [], 0
    for symbol, length in zip([None, *batch["phonemes"], None], durations):
        tokens.append({"symbol": symbol, "start": start - cut, "frames": length})
        start += length
    tokens[0].update(start=0, frames=durations[0] - cut)
    out = {
        "kokoro": (audio[cut * HOP:], {
            "what": "Kokoro bf_emma, the teacher, and the pitch labels of its audio.",
            "tokens": tokens,
            "peak": peaks(audio[cut * HOP:]),
            "kokoro_hz": line(f0, f0 > 10.0)[cut:],
            "pyin_hz": line(pyin_f0, pyin_voiced)[cut:],
            "rmvpe_hz": line(rmvpe_f0, rmvpe_voiced)[cut:],
        })
    }
    base = plan(model, batch)
    # Keep the file name teacher-run1.wav for the pinned student so existing embeds keep working
    # until chapters are rewritten; the label is the current release.
    out["run1"] = sample(
        base,
        speak(model, base),
        f"Run 6 / arm 23 at 50,000 steps (release {RELEASE['tag']}), on its own plan.",
    )
    if run2:
        other = student_from_checkpoint(torch.load(run2, map_location="cpu", weights_only=True))
        plan2 = plan(other, batch)
        out["run2"] = sample(plan2, speak(other, plan2), "An older student checkpoint, on its own plan.")
    return out

# --- the files -------------------------------------------------------------------------------------


def write_wav(path, audio):
    """16-bit PCM WAV. The same audio gives the same bytes."""
    import soundfile

    path.parent.mkdir(parents=True, exist_ok=True)
    soundfile.write(str(path), np.clip(np.asarray(audio, dtype=np.float32), -1, 1), SAMPLE_RATE, subtype="PCM_16",
                    format="WAV")


def check_sentences(texts, aula):
    """Refuse a sentence that is too close to the test set of aula's `projects/` (testset.py). Returns the
    test set's origin: the aula commit and the SHA-256 of its sentences."""
    from .data.testset import TestSet

    test = TestSet.from_aula(Path(aula))
    for name, text in texts.items():
        why = test.match(text)
        if why:
            raise ValueError(f"sentence {name!r} is in the test set: {why}")
    return test.origin


def make(out, release=None, kokoro_dir=ROOT / "data" / "kokoro", rmvpe_dir=ROOT / "data" / "rmvpe", aula=None,
         run2=None, curves_file=None):
    """Write the samples, their data and `manifest.json` to `out`. Returns the manifest."""
    import torch

    from .release import load

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model = load(release_dir() if release is None else Path(release))
    test = check_sentences(SENTENCES, aula) if aula else None
    batches = tokens(SENTENCES)

    made = {}
    for prefix, group in (
        ("main", student_samples(model, batches["main"])),
        ("end", end_samples(model, batches["end"])),
        ("teacher", teacher_samples(model, batches["teacher"], kokoro_dir, rmvpe_dir, run2)),
    ):
        made.update({f"{prefix}-{name}": value for name, value in group.items()})

    out = Path(out)
    files = {}
    for name, (audio, data) in made.items():
        data["samples"] = len(audio)
        write_wav(out / f"{name}.wav", audio)
        (out / f"{name}.json").write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
        files[f"{name}.wav"] = file_sha256(out / f"{name}.wav")
        files[f"{name}.json"] = file_sha256(out / f"{name}.json")

    manifest = {
        "version": VERSION,
        "checkpoint": {"release": RELEASE["tag"], "files": RELEASE["files"]},
        "run2": None if not run2 else {"file": Path(run2).name, "sha256": file_sha256(Path(run2))},
        "sentences": SENTENCES,
        "test_set": test,
        "sample_rate": SAMPLE_RATE,
        "hop": HOP,
        "torch": torch.__version__,
        "threads": 1,
        "files": files,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if curves_file:
        everything = {name: data for name, (_, data) in made.items()}
        Path(curves_file).write_text(json.dumps(everything, separators=(",", ":")) + "\n", encoding="utf-8")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description="Make the speech samples of the video (issue #64)")
    parser.add_argument("out", nargs="?", type=Path, default=ROOT / "exports" / "speech-samples")
    parser.add_argument("--release", type=Path,
                        help="A folder with model.safetensors and config.json (default: the pinned release)")
    parser.add_argument("--kokoro", type=Path, default=ROOT / "data" / "kokoro")
    parser.add_argument("--rmvpe", type=Path, default=ROOT / "data" / "rmvpe")
    parser.add_argument("--aula", type=Path, help="A clone of aula: refuse a sentence of its test set")
    parser.add_argument("--run2", type=Path, help="A checkpoint of run 2: also make its teacher sample")
    parser.add_argument("--curves", type=Path, help="Write the data of all samples to this JSON file")
    args = parser.parse_args(argv)
    manifest = make(args.out, args.release, args.kokoro, args.rmvpe, args.aula, args.run2, args.curves)
    print(f"wrote {len(manifest['files'])} files to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
