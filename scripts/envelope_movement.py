"""How the mouth moves: the student against its teacher on the validation clips, and what else could get worse. On the CPU:

    CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/envelope_movement.py <set folder> <checkpoint>[@<rule>] ... [--workers 5]

"<checkpoint>@3.5" is the voice with the rule of aula_voice.movement at 3.5 dB on its output: the target of aula_voice.learn_rule.

The clips are those of 3 to 9 seconds (329 of full-016-george-g2p). The student speaks with the teacher's durations, pitch,
voicing and energy, so the two sounds have the same times. All have
Config.breath_noise when they have unvoiced_noise.

The envelope is that of CheapTrick (WORLD): windows of 3 periods, so the pitch is not in it. It has a value each 2.5 ms.
A glide is the 120 ms around the border of two voiced sounds, one of them a vowel. The columns:

    slow, fast, faster  the size of the movement of the envelope below 4 kHz in the glides, against the teacher's:
                        6 to 12, 12 to 25 and 25 to 50 Hz. 1 is the teacher.
    same                the correlation of the fast movement with the teacher's
    flat                the part of the glides whose fast movement is smaller than 1.13 dB
    size                the fast movement of each glide in dB: the part of the glides under 1.5 dB, the median, the part over
                        2.5 dB, and the median in each quarter of the glides (from the teacher's smallest to its largest)
    steady              the fast size inside the long vowels, against the teacher's
    contrast            how far the formants stand over the valleys, against the teacher's
    rise                the steepest rise of 2 to 8 kHz at t, k, p and "ch" (dB in 5 ms): a small one is a soft consonant
    clicks              for each minute of voiced sound, the 2.5 ms pieces of 6 to 11 kHz more than 15 dB above the 40 ms
                        around them
    voiced, unvoiced    the level against the teacher's (dB) of 0.1-1, 1-2, 2-3, 3-4.5, 4.5-7 and 7-11 kHz. A high level of the
                        last two in voiced sound is hiss.
    pitch, voicing      of the student's own prediction on the teacher's durations: the mean error in semitones, and the
                        part of the frames with the right voicing
"""

import argparse
import multiprocessing
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import median_filter
from scipy.signal import butter, hilbert, sosfiltfilt

from aula_voice.config import Config
from aula_voice.dataset import Clips, collate
from aula_voice.model import Student
from aula_voice.movement import movement_change
from aula_voice.text import VOCAB

RATE, HOP, SUB = 24000, 300, 60   # SUB: the samples between two values of the envelope
STEP = HOP // SUB
FFT = 1024
SYMBOL = {i: s for s, i in VOCAB.items()} | {0: "#"}
VOWELS, SONORANTS, VOICED_FRICATIVES = set("aɑɒæʌəɐɛɜeiɪoɔuʊ"), set("nmŋlɹjwɾrɲʎʝ"), set("ðvzʒ")
NASAL = "\u0303"   # the tilde of Portuguese, a token of its own
VOICED = VOWELS | SONORANTS | VOICED_FRICATIVES
GRID = 700 * (10 ** (np.linspace(180, 2840, 60) / 2595) - 1)   # 120 Hz to 8 kHz, even on the mel scale
LOW = GRID < 4000
RATES = ((6, 12), (12, 25), (25, 50))
BANDS = ((100, 1000), (1000, 2000), (2000, 3000), (3000, 4500), (4500, 7000), (7000, 11000))
FLAT = 1.13


def envelope(wave, pitch):
    """The level (dB) of the envelope [pieces, GRID]: CheapTrick."""
    count, wave = len(wave) // SUB, np.pad(np.asarray(wave, float), 600)
    frequency, out = np.arange(FFT // 2 + 1) * RATE / FFT, np.empty((len(wave) // SUB - 20, len(GRID)))
    hz = np.interp(np.arange(count) * SUB + SUB / 2, np.arange(len(pitch)) * HOP + HOP / 2, pitch).clip(70, 400)
    offset, lag = np.arange(-FFT // 2, FFT // 2), np.minimum(np.arange(FFT), FFT - np.arange(FFT)) / RATE
    for start in range(0, count, 256):
        t = np.arange(start, min(count, start + 256))
        h, row = hz[t][:, None], np.arange(len(t))[:, None]
        place = offset[None] * h / RATE / 1.5   # a Hann window of 3 periods
        window = np.where(abs(place) < 1, 0.5 + 0.5 * np.cos(np.pi * place), 0)
        window /= np.sqrt((window ** 2).sum(1, keepdims=True))
        piece = wave[((t * SUB + SUB // 2 + 600)[:, None] + offset[None]).clip(0, len(wave) - 1)] * window
        power = abs(np.fft.rfft(piece, axis=1)) ** 2 + 1e-10
        # A mean over 2/3 of the pitch in frequency, then a lifter: no harmonic stays.
        full = np.concatenate([power[:, 40:0:-1], power, power[:, -2:-42:-1]], 1)
        total = np.concatenate([np.zeros((len(t), 1)), np.cumsum(full, 1)], 1)
        half = h / 3 / (RATE / FFT)
        first = np.arange(FFT // 2 + 1)[None] + 40.5 - half

        def at(z):
            i = z.astype(int)
            return total[row, i] * (1 - (z - i)) + total[row, i + 1] * (z - i)

        cepstrum = np.fft.irfft(np.log((at(first + 2 * half) - at(first)) / (2 * half)), axis=1)
        z = lag[None] * h
        smooth = np.fft.rfft(cepstrum * np.sinc(z) * (1.18 - 0.18 * np.cos(2 * np.pi * z)), axis=1).real
        for i, values in zip(t, smooth):
            out[i] = np.interp(GRID, frequency, values) * 10 / np.log(10)
    return out - 10 * np.log10((10 ** (out[:, GRID < 5000] / 10)).mean(1, keepdims=True))   # the level of a piece is not in it


def movement(shape, low, high):
    rate = RATE / SUB
    return sosfiltfilt(butter(2, [low, high], "bandpass", fs=rate, output="sos"), shape, axis=0,
                       padlen=min(60, len(shape) - 1))[:, LOW]


def contrast(shape):
    """The part of the envelope at the scale of the formants (100 to 600 mel)."""
    centred, kernel = shape - shape.mean(1, keepdims=True), np.hanning(27) / np.hanning(27).sum()
    slow = np.apply_along_axis(lambda row: np.convolve(np.pad(row, 13, "edge"), kernel, "valid"), 1, centred)
    return (centred - slow)[:, LOW]


def places(sounds, voiced):
    """The middle of each glide, and a mask of the inside of the long vowels (45 ms from their ends), in pieces."""
    voiced = np.repeat(voiced, STEP)
    real = [s for s in sounds if s[0].isalpha()]
    glides, steady = [], np.zeros(len(voiced), bool)
    for (a, _, end), (b, start, _) in zip(real, real[1:]):
        if a in VOICED and b in VOICED and (a in VOWELS or b in VOWELS) and start - end <= 3:
            middle = (end + start) * STEP // 2
            if middle >= 24 and middle + 24 < len(voiced) and voiced[middle - 16:middle + 16].all():
                glides.append(middle)
    for a, start, end in real:
        if a in VOWELS and end - start >= 8:
            steady[start * STEP + 18:end * STEP - 18] = True
    return glides, steady & voiced


def band(wave, low, high):
    return sosfiltfilt(butter(4, [low, high], "bandpass", fs=RATE, output="sos"), wave)


def rises(wave, sounds):
    power = np.abs(hilbert(band(wave, 2000, 8000))) ** 2
    level = 20 * np.log10(np.sqrt(np.convolve(power, np.ones(48) / 48, "same"))[::24] + 1e-6)
    found = [level[max(0, a * HOP // 24 - 10):b * HOP // 24 + 30] for s, a, b in sounds if s in "tkpʧ" and b - a >= 2]
    return [float((x[5:] - x[:-5]).max()) for x in found if len(x) > 10]


def clicks(wave, voiced):
    """(clicks, pieces of voiced sound at least 25 ms from its ends)"""
    power = band(wave, 6000, 11000) ** 2
    level = 10 * np.log10(power[:len(power) // SUB * SUB].reshape(-1, SUB).mean(1) + 1e-10)
    inside = np.repeat(np.convolve(np.pad(voiced.astype(int), 2), np.ones(5, int), "valid") == 5, STEP)[:len(level)]
    over = level[:len(inside)] - median_filter(level, 17)[:len(inside)] > 15
    return int((over & inside).sum()), int(inside.sum())


def add_rule(model, rule):
    """The head of `model` gets the rule on its output."""
    parts = model.head.parts

    def ruled(hidden, condition, mask):
        level, phase, (noise,), phasor = parts(hidden, condition, mask)
        change = movement_change(model.config, rule, level, noise, condition, mask)
        return level + change, phase, [noise + change], phasor

    model.head.parts = ruled


def load(name):
    path, _, rule = name.partition("@")
    state = torch.load(path, map_location="cpu", weights_only=True)
    config = Config.from_dict(state["config"])
    config = replace(config, breath_noise=config.unvoiced_noise > 0)
    model = Student(config).eval()
    model.load_state_dict(state["model"])
    if rule:
        add_rule(model, float(rule))
    return model


@torch.inference_mode()
def speak(model, item):
    """(the wave with the teacher's prosody, the student's own prosody), on the teacher's durations."""
    batch = collate([item], torch.device("cpu"))
    hidden, mask = model.encode(batch["tokens"], batch["token_lengths"], batch["speakers"])
    frames, frame_mask, _, _ = model.expand(hidden, batch["durations"], mask, batch["speakers"])
    prosody_hidden, prediction = model.predict_prosody(frames, frame_mask, batch["tokens"])
    wave = model.decode(prosody_hidden, batch["prosody"], frame_mask)[0].numpy().astype(float)
    return wave, model.hard_prosody(prediction)[0].numpy()


def open_set(folder, config):
    return Clips(folder, "validation", config, preload=False, pitch_labels=None)


def measure(job):
    folder, names, part, parts = job
    torch.set_num_threads(1)
    models = {name: load(name) for name in names}
    clips = open_set(folder, next(iter(models.values())).config)
    out = {name: defaultdict(list) for name in ("teacher", *names)}
    chosen = [i for i, row in enumerate(clips.rows) if 3 <= (row["frames"][1] - row["frames"][0]) * HOP / RATE <= 9]
    for i in chosen[part::parts]:
        item = clips[i]
        durations, target = item["durations"].tolist(), item["prosody"].numpy()
        ends = np.cumsum(durations)
        sounds = []
        for t, d, e in zip(item["tokens"], durations, ends):
            if SYMBOL[int(t)] == NASAL and sounds:   # the second half of the frames of a nasal sound
                sounds[-1] = (*sounds[-1][:2], int(e))
            else:
                sounds.append((SYMBOL[int(t)], int(e - d), int(e)))
        voiced = target[:, 1] > 0.5
        glides, steady = places(sounds, voiced)
        waves = {"teacher": item["wave"].numpy().astype(float)}
        for name, model in models.items():
            waves[name], own = speak(model, item)
            right = own[:, 1].astype(bool) == voiced
            out[name]["pitch"].append((12 / np.log(2) * abs(own[:, 0] - target[:, 0])[voiced].sum(), voiced.sum()))
            out[name]["voicing"].append((right.sum(), len(right)))
        reference, samples = None, np.repeat(voiced, HOP)
        for name, wave in waves.items():
            row, wave = out[name], wave[:len(samples)]
            shape = envelope(wave, 200 * np.exp(target[:, 0]))
            moves, peaks = [movement(shape, *r) for r in RATES], contrast(shape)
            reference = reference or moves
            for g in glides:
                piece = slice(g - 24, g + 24)
                if g + 24 < len(shape):
                    row["glides"].append([v for m, r in zip(moves, reference) for v in (
                        (m[piece] ** 2).mean(), (m[piece] * r[piece]).mean(), (r[piece] ** 2).mean())]
                        + [(peaks[piece] ** 2).mean()])
            inside = steady[:len(shape)]
            row["steady"].append(((moves[1][inside] ** 2).sum(), inside.sum()))
            row["rise"] += rises(wave, sounds)
            row["clicks"].append(clicks(wave, voiced))
            powers = np.array([band(wave, *edges) ** 2 for edges in BANDS])
            row["voiced"].append(powers[:, samples[:len(wave)]].sum(1))
            row["unvoiced"].append(powers[:, ~samples[:len(wave)]].sum(1))
    return {name: dict(row) for name, row in out.items()}, len(chosen[part::parts])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("set", type=Path)
    parser.add_argument("checkpoints", nargs="+")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    jobs = [(args.set, args.checkpoints, part, args.workers) for part in range(args.workers)]
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        results = pool.map(measure, jobs)
    total = {name: {key: np.array([v for result, _ in results for v in result[name].get(key, [])], float)
                    for key in ("glides", "steady", "rise", "clicks", "voiced", "unvoiced", "pitch", "voicing")}
             for name in ("teacher", *args.checkpoints)}
    teacher = total["teacher"]
    print(f"{sum(count for _, count in results)} clips, {len(teacher['glides'])} glides")
    for name, row in total.items():
        g = row["glides"]
        size = [np.sqrt(g[:, 3 * i].sum() / g[:, 3 * i + 2].sum()) for i in range(3)]
        same = g[:, 4].sum() / np.sqrt(g[:, 3].sum() * g[:, 5].sum())
        steady = np.sqrt(row["steady"][:, 0].sum() / teacher["steady"][:, 0].sum())
        peaks = np.sqrt(g[:, -1].sum() / teacher["glides"][:, -1].sum())
        found, pieces = row["clicks"].sum(0)
        print(f"\n{name}\n  slow {size[0]:.2f}  fast {size[1]:.2f}  faster {size[2]:.2f}  same {same:.2f}"
              f"  flat {100 * (np.sqrt(g[:, 3]) < FLAT).mean():.1f}%  steady {steady:.2f}  contrast {peaks:.2f}"
              f"  rise {row['rise'].mean():.1f}  clicks {found / (pieces * SUB / RATE / 60):.1f}")
        size, quarter = np.sqrt(g[:, 3]), np.argsort(np.argsort(g[:, 5])) * 4 // len(g)
        print(f"  size  under 1.5 dB {100 * (size < 1.5).mean():.1f}%  median {np.median(size):.2f}  over 2.5 dB "
              f"{100 * (size > 2.5).mean():.1f}%  by quarter " + " ".join(f"{np.median(size[quarter == q]):.2f}" for q in range(4)))
        for key in ("voiced", "unvoiced"):
            level = 10 * np.log10(row[key].sum(0) / teacher[key].sum(0))
            print(f"  {key:9s}" + " ".join(f"{v:+.2f}" for v in level))
        if len(row["pitch"]):
            error, voicing = row["pitch"].sum(0), row["voicing"].sum(0)
            print(f"  pitch {error[0] / error[1]:.2f} st  voicing {100 * voicing[0] / voicing[1]:.1f}%")


if __name__ == "__main__":
    main()
