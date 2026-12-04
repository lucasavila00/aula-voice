"""f16 weights against fp32 for a checkpoint or release: durations, F0, SNR, log mel and the HF pulse (issue #99).

    uv run --frozen python scripts/f16_source_check.py --data DATA --out OUT NAME=MODEL [NAME=MODEL ...]

MODEL is a release folder (model.safetensors and config.json) or a checkpoint of aula_voice.train. For each model,
the variants of aula_voice.f16 (the weights rounded to float16 and widened again, the math in float32, as aula's
engine runs them) are compared with the fp32 model on the texts: 13 validation clips of DATA (every 35th) and the 9
probes of the listening page (as aula's batches). For each variant:

- texts with other token durations than fp32;
- on the texts with the same durations: the largest F0 difference (Hz and cents, on the frames that both call voiced),
  the lowest and the median SNR, and the mean log-mel L1 (train.py's mel loss);
- the HF pulse (the median over voiced 30 ms windows of the peak over the mean of the 3-8 kHz envelope;
  bench/hf_pulse.py's measure), on all texts. Kokoro is about 3.7.

It writes OUT/report.json, and the audio of probes p0, p1 and p2 as OUT/<n>-<name>-<variant>/probe-<id>.wav for
`aula_voice.play` (the mixed variants first).
"""

import argparse
import json
import math
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from scipy.signal import butter, hilbert, sosfiltfilt

from aula_voice import aula_text
from aula_voice.config import Config
from aula_voice.dataset import Clips
from aula_voice.f16 import TEXT_PROSODY_SIDE, TEXT_SIDE, half_model, snr_db
from aula_voice.losses import SpectralLoss
from aula_voice.model import Student
from aula_voice.release import load

ROOT = Path(__file__).resolve().parents[1]
RATE, WINDOW = 24000, 720
BAND = butter(4, [3000, 8000], btype="band", fs=RATE, output="sos")
# The order of the page: the mixed variants first.
VARIANTS = (("f16-text-fp32", TEXT_SIDE), ("f16-text-prosody-fp32", TEXT_PROSODY_SIDE), ("fp32", None), ("f16-all", ()))
LISTEN = ("p0", "p1", "p2")


def model_of(path):
    path = Path(path)
    if path.is_dir():
        return load(path)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = Student(Config.from_dict(state["config"]))
    model.load_state_dict(state["model"])
    return model.eval()


def hf_windows(y):
    """The peak over the mean of the 3-8 kHz envelope in each fully voiced 30 ms window (bench/hf_pulse.py)."""
    envelope = np.abs(hilbert(sosfiltfilt(BAND, y)))
    _, voiced, _ = librosa.pyin(y, fmin=60, fmax=400, sr=RATE, frame_length=1024, hop_length=WINDOW // 6)
    out = []
    for start in range(0, len(y) - WINDOW, WINDOW):
        frames = voiced[start // (WINDOW // 6):(start + WINDOW) // (WINDOW // 6)]
        if len(frames) and frames.all():
            window = envelope[start:start + WINDOW]
            if window.mean() > 0:
                out.append(window.max() / window.mean())
    return out


def render(model, batches):
    """(audio, durations, pitch in Hz per frame with NaN where unvoiced) of a text: its batches, joined."""
    pitch, waves, durations = [], [], []
    original = model.head.forward

    def capture(hidden, condition, mask=None):
        hz = model.config.pitch_reference_hz * torch.exp(condition[0, :, 0].double())
        pitch.append(torch.where(condition[0, :, 1] > 0.5, hz, torch.full_like(hz, math.nan)).numpy())
        return original(hidden, condition, mask)

    model.head.forward = capture
    try:
        with torch.inference_mode():
            for ids in batches:
                tokens = torch.tensor([[0, *ids, 0]])
                wave, samples, frames = model.synthesize(tokens, torch.tensor([tokens.shape[1]]), torch.tensor([0]))
                waves.append(wave[0, :int(samples[0])].float().numpy())
                durations += frames[0].tolist()
    finally:
        model.head.forward = original
    return np.concatenate(waves), durations, np.concatenate(pitch)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, required=True, help="A data set: its validation clips are texts")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("models", nargs="+", help="NAME=MODEL (a release folder or a checkpoint)")
    args = parser.parse_args()
    probes = json.loads((ROOT / "listen/probes.json").read_text(encoding="utf-8"))
    probe_batches = [[b["ids"] for b in batches] for batches in aula_text.token_batches([p["text"] for p in probes])]
    spectral = SpectralLoss(RATE)
    report = {}
    args.out.mkdir(parents=True, exist_ok=True)
    # Only the token ids of the clips are used: read them with the settings of the set.
    clips = Clips(args.data, "validation", Config(voiced_vowels=False, duration_labels="own-sound"), preload=False,
                  pitch_labels="kokoro")
    texts = [(f"clip-{i}", [clips[i]["tokens"][1:-1].tolist()]) for i in range(0, len(clips), 35)]
    texts += [(f"probe-{p['id']}", batches) for p, batches in zip(probes, probe_batches)]
    for number, item in enumerate(args.models):
        name, path = item.split("=", 1)
        reference = model_of(path)
        fp32 = {key: render(reference, batches) for key, batches in texts}
        report[name] = {}
        for index, (variant, keep) in enumerate(VARIANTS):
            model = reference if keep is None else half_model(reference, keep)
            out = fp32 if keep is None else {key: render(model, batches) for key, batches in texts}
            row = {"texts": len(texts), "texts_with_other_durations": 0, "snr_db": [], "mel_l1": [],
                   "f0_max_difference_hz": 0.0, "f0_max_difference_cents": 0.0}
            windows = []
            for key, _ in texts:
                (wave_a, frames_a, pitch_a), (wave_b, frames_b, pitch_b) = fp32[key], out[key]
                windows += hf_windows(wave_b.astype(np.float64))
                if frames_a != frames_b:
                    row["texts_with_other_durations"] += 1
                    continue
                both = ~np.isnan(pitch_a) & ~np.isnan(pitch_b)
                if both.any():
                    row["f0_max_difference_hz"] = max(row["f0_max_difference_hz"],
                                                      float(np.abs(pitch_a[both] - pitch_b[both]).max()))
                    row["f0_max_difference_cents"] = max(row["f0_max_difference_cents"],
                                                         float(np.abs(1200 * np.log2(pitch_b[both] / pitch_a[both])).max()))
                if keep is not None:
                    row["snr_db"].append(snr_db(wave_a, wave_b))
                    _, mel = spectral(torch.from_numpy(wave_b)[None], torch.from_numpy(wave_a)[None],
                                      torch.tensor([wave_a.size]))
                    row["mel_l1"].append(float(mel))
            snrs = [s for s in row.pop("snr_db") if math.isfinite(s)]
            mels = row.pop("mel_l1")
            row.update(snr_db_median=float(np.median(snrs)) if snrs else None, snr_db_lowest=min(snrs, default=None),
                       mel_l1_mean=float(np.mean(mels)) if mels else None,
                       hf_pulse=round(float(np.median(windows)), 2) if windows else None)
            report[name][variant] = row
            print(json.dumps({name: {variant: row}}), flush=True)
            folder = args.out / f"{number * len(VARIANTS) + index + 1}-{name}-{variant}"
            folder.mkdir(exist_ok=True)
            for probe in LISTEN:
                sf.write(folder / f"probe-{probe}.wav", out[f"probe-{probe}"][0], RATE, subtype="PCM_16")
    (args.out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
