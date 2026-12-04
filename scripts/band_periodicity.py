"""Band periodicity (issue #78): how clean the harmonics of the audio are, in four bands.

In each band (0-1, 1-2, 2-4 and 4-8 kHz), on the voiced frames of the labels: the best normalized
autocorrelation of the band-passed audio at the period of the label F0 (within 6 %), over a window of
1,200 samples centred on the frame. The number of a band is the mean over the voiced frames of all
clips. 1.0 is a perfectly periodic sound. On the 426 validation clips of `full-011-kokoro-f0-phonevoice`,
Kokoro is 0.847, 0.548, 0.412 and 0.299, and Kokoro's magnitude with a random phase in each frame (the
floor: harmonics that are not coherent) is 0.718, 0.472, 0.359 and 0.277.

For each checkpoint, the head speaks each validation clip of the set on its labels (Kokoro's durations,
the recorded pitch, voicing and energy: teacher forcing, `TrainingSystem.objective`), one clip at a time,
in float32 and eval mode. A row also has:
- above_4k_db and low_60_100_db: the energy above 4 kHz and at 60-100 Hz, over the voiced frames, in dB
  of the total energy of these frames (2,048-point STFT);
- teacher_mel, teacher_stft, predicted_mel, predicted_stft: the losses of train.py's validation on the
  same clips (teacher: the acoustic stack gets the labels; predicted: it gets the model's own prosody,
  and the head still gets the labels), the mean over the clips.

- source_share_*: for the harmonic head, on the voiced frames, the share of the power of the head's
  spectrum (1,200-point frames) that comes from the source (gain x source), in the four bands and at
  8-12 kHz. The rest comes from the aperiodic part.

`--kokoro` adds a row for Kokoro's own audio. Run it with the code that loads the checkpoints (for runs 4
and 5 and later: the code that has `--pitch-labels`) and a GPU:

    PYTHONPATH=src python scripts/band_periodicity.py --data data/sets/full-011-kokoro-f0-phonevoice \\
        --pitch-labels kokoro --kokoro --out runs/periodicity.jsonl runs/pods/run5/milestone-00010000.pt
"""

import argparse
import inspect
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

BANDS = ((0, 1000), (1000, 2000), (2000, 4000), (4000, 8000))
RATE, HOP = 24000, 300
WINDOW = 1200
LAG_RANGE = 0.06
LEVEL_FFT = 2048


def band_name(low, high):
    return f"periodicity_{low // 1000}_{high // 1000}k"


def bandpass(x, low, high, rate=RATE):
    """The part of x between low and high Hz (an ideal filter, by FFT)."""
    spectrum = np.fft.rfft(x)
    frequency = np.fft.rfftfreq(len(x), 1 / rate)
    spectrum[(frequency < low) | (frequency >= high)] = 0
    return np.fft.irfft(spectrum, n=len(x))


def frame_periodicity(y, f0, voiced, rate=RATE, hop=HOP):
    """The best normalized autocorrelation of y in each voiced frame (a list; frames whose window or
    lags leave the audio, or that are silent, are left out). Frame t is centred on t*hop + hop/2."""
    values = []
    half = WINDOW // 2
    for t in np.flatnonzero(voiced):
        period = rate / f0[t]
        lags = range(int(period / (1 + LAG_RANGE)), int(period / (1 - LAG_RANGE)) + 2)
        start = t * hop + hop // 2 - half
        if start < 0 or start + WINDOW + lags[-1] > len(y):
            continue
        segment = y[start:start + WINDOW]
        energy = segment @ segment
        if energy < 1e-10:
            continue
        best = -1.0
        for lag in lags:
            other = y[start + lag:start + lag + WINDOW]
            best = max(best, float(segment @ other) / math.sqrt(energy * float(other @ other) + 1e-20))
        values.append(best)
    return values


def periodicity(x, f0, voiced, rate=RATE, hop=HOP):
    """{band name: [the value of each voiced frame]} for audio x [S], F0 [T] in Hz and voicing [T]."""
    x = np.asarray(x, np.float64)
    f0 = np.asarray(f0, np.float64)
    voiced = (np.asarray(voiced) > 0.5) & (f0 > 0)
    return {band_name(low, high): frame_periodicity(bandpass(x, low, high, rate), f0, voiced, rate, hop)
            for low, high in BANDS}


def band_power(x, voiced, rate=RATE, hop=HOP):
    """(power [bins, frames], frequency [bins]) of the voiced frames: a 2,048-point STFT with hop `hop`,
    frame j centred on sample j*hop (it takes the voicing of student frame j)."""
    import torch

    x = torch.as_tensor(np.asarray(x, np.float64))
    window = torch.hann_window(LEVEL_FFT, dtype=torch.float64)
    spectrum = torch.stft(x, LEVEL_FFT, hop, window=window, center=True, return_complex=True)
    power = (spectrum.abs() ** 2).numpy()
    voiced = np.asarray(voiced) > 0.5
    keep = voiced[np.clip(np.arange(power.shape[1]), 0, len(voiced) - 1)]
    return power[:, keep], np.fft.rfftfreq(LEVEL_FFT, 1 / rate)


SHARE_BANDS = (*BANDS, (8000, 12000))


class SourceShare:
    """Catches the two parts of the harmonic head's spectrum on each call (HarmonicHead.parts), and sums
    their power on the voiced frames of the condition, in each band."""

    def __init__(self, head):
        self.sums = {band: [0.0, 0.0] for band in SHARE_BANDS}
        self.active = True
        frequency = np.fft.rfftfreq(head.config.n_fft, 1 / head.config.sample_rate)
        self.masks = {band: frequency_mask(frequency, *band) for band in SHARE_BANDS}
        parts = head.parts

        def caught(hidden, condition, mask):
            harmonic, aperiodic = parts(hidden, condition, mask)
            if not self.active:
                return harmonic, aperiodic
            voiced = condition[..., 1] > 0.5
            if mask is not None:
                voiced = voiced & mask
            for band, keep in self.masks.items():
                for k, part in enumerate((harmonic, aperiodic)):
                    self.sums[band][k] += float(part[voiced][:, keep].abs().square().sum())
            return harmonic, aperiodic

        head.parts = caught

    def row(self):
        return {f"source_share_{low // 1000}_{high // 1000}k": h / (h + a) if h + a else math.nan
                for (low, high), (h, a) in self.sums.items()}


def frequency_mask(frequency, low, high):
    import torch

    return torch.as_tensor((frequency >= low) & (frequency < high))


class Totals:
    """The sums over clips: the frame values of each band, and the power of the level bands."""

    def __init__(self):
        self.bands = {band_name(low, high): [] for low, high in BANDS}
        self.power = {"total": 0.0, "above_4k": 0.0, "low_60_100": 0.0}
        self.clips = 0

    def add(self, x, f0, voiced):
        for name, values in periodicity(x, f0, voiced).items():
            self.bands[name] += values
        power, frequency = band_power(x, voiced)
        self.power["total"] += float(power.sum())
        self.power["above_4k"] += float(power[frequency >= 4000].sum())
        self.power["low_60_100"] += float(power[(frequency >= 60) & (frequency < 100)].sum())
        self.clips += 1

    def row(self):
        total = self.power["total"] + 1e-30
        return {"clips": self.clips, **{k: float(np.mean(v)) if v else math.nan for k, v in self.bands.items()},
                "above_4k_db": float(10 * np.log10(self.power["above_4k"] / total + 1e-30)),
                "low_60_100_db": float(10 * np.log10(self.power["low_60_100"] / total + 1e-30))}


def label_pitch(item, reference_hz):
    """(F0 in Hz [T], voiced [T]) of a clip's labels."""
    prosody = item["prosody"].numpy()
    return reference_hz * np.exp(prosody[:, 0].astype(np.float64)), prosody[:, 1]


def open_clips(data, config, pitch_labels):
    from aula_voice.dataset import Clips

    extra = {"pitch_labels": pitch_labels} if pitch_labels else {}
    if extra and "pitch_labels" not in inspect.signature(Clips).parameters:
        raise SystemExit("--pitch-labels needs the code of run 4 or later")
    return Clips(data, "validation", config, preload=False, **extra)


def score_kokoro(clips, config, limit):
    totals = Totals()
    for i in range(min(limit, len(clips))):
        item = clips[i]
        f0, voiced = label_pitch(item, config.pitch_reference_hz)
        totals.add(item["wave"].numpy(), f0, voiced)
    return totals.row()


def score_checkpoint(path, data, pitch_labels, device, limit):
    import torch

    from aula_voice.config import Config
    from aula_voice.dataset import collate
    from aula_voice.train import TrainingSystem

    state = torch.load(path, map_location="cpu", weights_only=True)
    config = Config.from_dict(state["config"])
    clips = open_clips(data, config, pitch_labels)
    system = TrainingSystem(config)
    system.load_state_dict(state["system"])
    system.to(device).eval()
    weights = state["recipe"]["weights"]
    share = SourceShare(system.model.head) if hasattr(system.model.head, "parts") else None
    totals, losses = Totals(), dict.fromkeys(("teacher_mel", "teacher_stft", "predicted_mel", "predicted_stft"), 0.0)
    count = min(limit, len(clips))
    with torch.no_grad():
        for i in range(count):
            item = clips[i]
            batch = collate([item], device)
            for name, probability in (("teacher", 1.0), ("predicted", 0.0)):
                torch.manual_seed(0)
                if share is not None:
                    share.active = name == "teacher"   # the audio that the periodicity scores
                _, metrics, auxiliary = system.objective(batch, probability, weights)
                losses[f"{name}_mel"] += float(metrics["mel"]) / count
                losses[f"{name}_stft"] += float(metrics["stft"]) / count
                if name == "teacher":
                    wave = auxiliary["wave"][0].float().cpu().numpy()
            f0, voiced = label_pitch(item, config.pitch_reference_hz)
            totals.add(wave, f0, voiced)
    return {"step": int(state["step"]), "head": config.head, **totals.row(), **losses,
            **(share.row() if share is not None else {})}


def main(argv=None):
    import torch

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", nargs="*", type=Path, help="checkpoints of aula_voice.train")
    parser.add_argument("--data", type=Path, required=True, help="a data set folder (its validation clips)")
    parser.add_argument("--pitch-labels", help="the --pitch-labels of the runs (kokoro for runs 4 and 5)")
    parser.add_argument("--kokoro", action="store_true", help="add a row for Kokoro's own audio")
    parser.add_argument("--limit", type=int, default=1_000_000, help="score only the first clips")
    parser.add_argument("--out", type=Path, help="add the rows to this JSON-lines file")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rows = []
    if args.kokoro:
        from aula_voice.config import Config

        # The labels of runs 4 and 5 go with a model without the vowel rule (dataset.Clips checks it).
        config = Config(**({"voiced_vowels": False} if args.pitch_labels == "kokoro" else {}))
        rows.append({"name": "kokoro", **score_kokoro(open_clips(args.data, config, args.pitch_labels), config,
                                                       args.limit)})
    for path in args.checkpoints:
        began = time.time()
        rows.append({"name": str(path), **score_checkpoint(path, args.data, args.pitch_labels,
                                                            torch.device(args.device), args.limit)})
        print(f"{path}: {time.time() - began:.0f} s", file=sys.stderr)
    for row in rows:
        print(json.dumps(row, sort_keys=True))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("a", encoding="utf-8") as stream:
            stream.writelines(json.dumps(row, sort_keys=True) + "\n" for row in rows)


if __name__ == "__main__":
    main()
