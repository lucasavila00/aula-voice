"""The real values of the head of one release on one sentence, for the video "Inside the Head" (issue #133).

    uv run --frozen python -m aula_voice.head_inside [--release DIR] [--json FILE] [--samples DIR]

The script runs the released model (`RELEASE`, v0.2.12) on `SENTENCE`, and follows the head
(`ConvNeXtSourceHead`) step by step with the same modules and the same functions as
`ConvNeXtSourceHead.spectrum` and `Head.forward`. It checks that its steps give the same wave as the model,
then writes:

- `--json FILE`: the tensors that the video draws (one frame, its neighbours, and a few curves of the
  whole sentence), rounded, as one small JSON file. That is data, not audio.
- `--samples DIR`: three WAV files (16 bit, 24 kHz) of the sentence: the whole head, its harmonic part alone
  and its aperiodic part alone, and `manifest.json` with the release and the SHA-256 of each file. The inverse
  STFT is linear, so the two parts add up to the whole.

The model has no noise input, so each run gives the same files on one machine (one thread).
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data.pins import fetch, file_sha256
from .model import hann, istft_crop, source_band, time_noise
from .samples import plan, tokens, write_wav

ROOT = Path(__file__).resolve().parents[2]
VERSION = 1

# Run 7 arm 38 at step 50,000 (release v0.2.12): fp32 weights and settings.
RELEASE = {
    "tag": "v0.2.12",
    "url": "https://github.com/lucasavila00/aula-voice/releases/download/v0.2.12/",
    "files": {
        "model.safetensors": "40afe72bce55b9950ae5d872c79146101a816158feeeb353f3ef588154aea70d",
        "config.json": "f7806e97672217faa8a10f76c69953e5ba0360eb1df13b089f5b5bf9c5c62393",
    },
}

SENTENCE = "At about eight steps a second."
WORD = "eight"   # the word of the frame that the video follows
HARMONIC = 3     # the harmonic that the video follows in its bin
HIGH_HZ = 3200   # a bin above the band limit, where the trunk makes the phase itself
LEAD_FRAMES = 4  # frames of the first pad that the clips and the curves keep
TAIL_FRAMES = 8  # frames of the last pad that they keep
WINDOW_FRAMES = 3  # the frames t - 1, t, t + 1 of the inverse STFT


def release_dir(directory: Path = ROOT / "exports" / RELEASE["tag"]) -> Path:
    """The release files in `directory`, downloaded and checked."""
    for name, sha in RELEASE["files"].items():
        fetch(RELEASE["url"] + name, directory / name, sha)
    return directory


def rounded(values, digits=4):
    """A list (or a list of lists) of floats, rounded."""
    if isinstance(values, torch.Tensor):
        values = values.detach()
    array = np.asarray(values, dtype=np.float64)
    return np.round(array, digits).tolist()


def trace(head, hidden, condition):
    """Every step of the head (ConvNeXtSourceHead) on one row with no padding: a dict of tensors.

    hidden [1, T, channels], condition [1, T, 3]. The same modules and functions as
    ConvNeXtSourceHead.spectrum and Head.forward (with a mask of ones)."""
    c = head.config
    mask = torch.ones(condition.shape[:2], dtype=torch.bool)
    out = {"hidden": hidden[0], "condition": condition[0]}
    with torch.no_grad():
        source = head.source(condition, mask)
        spectrum = head.source_spectrum(source, hidden.shape[1])
        features, phasor = head.source_features(spectrum)
        out.update(source=source[0], source_spectrum=spectrum[0], features=features[0], phasor=phasor[0])
        # The trunk (Head.trunk), one step at a time.
        x = torch.cat((hidden, condition), dim=-1)
        embedded = head.embed(x.transpose(1, 2)).transpose(1, 2)
        extra = head.source_in(features)
        x = head.norm_in(embedded + extra)
        out.update(embedded=embedded[0], source_in=extra[0], block_input=x[0])
        blocks = []
        for index, block in enumerate(head.blocks):
            depthwise = block.depthwise(x.transpose(1, 2)).transpose(1, 2)
            normed = block.norm(depthwise)
            inner = block.expand(normed)
            expanded = F.gelu(inner)
            projected = block.project(expanded)
            change = block.gamma * projected
            if index == 0:
                out.update(depthwise=depthwise[0], normed=normed[0], inner=inner[0], expanded=expanded[0], projected=projected[0],
                           change=change[0])
            x = x + change
            blocks.append(x[0])
        out["blocks"] = torch.stack(blocks)
        output = head.out(head.norm_out(x)).float()
        log_magnitude, phase, aperiodic = output.split(head.bins, dim=-1)
        harmonic = torch.polar(torch.exp(log_magnitude.clamp(max=6.0)), phase) * phasor
        noise = head.noise_rows(harmonic.shape[1])
        noisy = torch.exp(aperiodic.clamp(max=6.0)) * noise
        out.update(log_magnitude=log_magnitude[0], phase=phase[0], aperiodic=aperiodic[0], harmonic=harmonic[0],
                   noise=noise, noisy=noisy[0])
        window = hann(c.istft_fft)
        parts = {}
        for name, part in (("harmonic", harmonic), ("aperiodic", noisy), ("wave", harmonic + noisy)):
            frames = torch.fft.irfft(part, n=c.istft_fft, dim=-1)
            parts[name] = istft_crop(frames, window, c.hop, hidden.shape[1], mask)[0]
            if name == "wave":
                out["frames"] = frames[0]
        out.update(window=window, wave_harmonic=parts["harmonic"], wave_aperiodic=parts["aperiodic"],
                   wave=parts["wave"])
    return out


def reach(head, hidden, condition, frame):
    """How much each input frame of the trunk moves the output of `frame`: the sum over channels of
    |d sum(output[frame]) / d input|, one value for each frame. It is 0 outside the receptive field."""
    mask = torch.ones(condition.shape[:2], dtype=torch.bool)
    x = torch.cat((hidden, condition), dim=-1).detach().requires_grad_(True)
    h, cond = x[..., :hidden.shape[-1]], x[..., hidden.shape[-1]:]
    with torch.enable_grad():
        output = head.trunk(h, cond, mask)
        output[0, frame].sum().backward()
    return x.grad[0].abs().sum(-1)


def word_frames(p):
    """The frames [start, stop) of each token, the pads included: a list of (symbol, start, frames)."""
    out, start = [], 0
    for symbol, length in zip([None, *p.phonemes, None], p.durations.tolist()):
        out.append((symbol, start, int(length)))
        start += int(length)
    return out


def pick_frames(spans):
    """The frames that the video follows: the middle of the vowel of "eight", of the /s/ and
    of the /t/ of "steps": (frame, symbol, start, frames) of each. `spans` is (symbol, start, frames) for each token."""
    words, current = [], []
    for symbol, start, length in spans[1:-1]:
        if symbol == " " or symbol == ".":
            if current:
                words.append(current)
            current = []
        else:
            current.append((symbol, start, length))
    if current:
        words.append(current)
    eight, steps = words[2], words[3]

    def middle(word, symbols):
        for symbol, start, length in word:
            if symbol in symbols:
                return start + length // 2, symbol, start, length
        raise ValueError(f"no {symbols} in {word}")

    vowel = middle(eight, "AeɪEI")
    s = middle(steps, "s")
    t = next((start + length // 2, symbol, start, length) for symbol, start, length in steps if symbol == "t")
    return {"vowel": vowel, "s": s, "t": t}


def angle(z):
    return float(torch.angle(z))


def collect(model, p, frame_of):
    """The JSON of the video: a dict."""
    c, head = model.config, model.head
    with torch.inference_mode():
        condition = torch.tensor(np.stack((p.pitch, p.voiced, p.energy), axis=-1), dtype=torch.float32)[None]
        mask = torch.ones(condition.shape[:2], dtype=torch.bool)
        hidden = model.acoustic_stack((p.hidden + model.prosody_projection(condition)) * mask[..., None], mask)
        reference = model.decode(p.hidden, condition, mask)[0]
    hidden, condition = hidden.clone(), condition.clone()
    steps = trace(head, hidden, condition)
    if not torch.allclose(steps["wave"], reference, atol=1e-5):
        raise RuntimeError("the steps of the trace do not give the model's wave")
    t = frame_of["vowel"][0]
    total = hidden.shape[1]
    first = max(0, int(p.durations[0]) - LEAD_FRAMES)
    last = min(total, total - int(p.durations[-1]) + TAIL_FRAMES)
    bin_hz = c.sample_rate / c.istft_fft
    f0 = head.frequency(condition[0, :, 0])
    harmonic_bin = int(round(HARMONIC * float(f0[t]) / bin_hz))
    high_bin = int(round(HIGH_HZ / bin_hz))
    pad = (c.istft_fft - c.hop) // 2
    input_band = source_band(c, c.source_fade)
    output_band = source_band(c)
    profile = reach(head, hidden, condition, t)
    field = torch.nonzero(profile > 0).flatten()

    def frame(i):
        return {
            "frame": i,
            "f0": round(float(f0[i]), 2),
            "voiced": int(condition[0, i, 1] > 0.5),
            "log_magnitude": rounded(steps["log_magnitude"][i], 3),
            "phase": rounded(steps["phase"][i], 3),
            "aperiodic": rounded(steps["aperiodic"][i], 3),
            "harmonic_magnitude": rounded(steps["harmonic"][i].abs(), 4),
            "aperiodic_magnitude": rounded(steps["noisy"][i].abs(), 4),
            "magnitude": rounded((steps["harmonic"][i] + steps["noisy"][i]).abs(), 4),
            "source_feature": rounded(steps["features"][i, :head.bins], 3),
        }

    def phasors(i, b):
        source = steps["phasor"][i, b]
        trunk = torch.polar(torch.ones(()), steps["phase"][i, b])
        return {
            "frame": i,
            "bin": b,
            "hz": round(b * bin_hz, 1),
            "source_angle": round(angle(source), 4),
            "source_magnitude": round(float(steps["source_spectrum"][i, b].abs()), 3),
            "trunk_angle": round(angle(trunk), 4),
            "output_angle": round(angle(steps["harmonic"][i, b]), 4),
            "magnitude": round(float(steps["harmonic"][i, b].abs()), 4),
        }

    block = steps["blocks"]
    previous = torch.cat((steps["block_input"][None], block[:-1]))
    windows = []
    for i in range(t - 1, t + WINDOW_FRAMES - 1):
        windows.append({
            "frame": i,
            "start": i * c.hop - pad,
            "frame_samples": rounded(steps["frames"][i], 5),
        })
    # the sum of the squared windows over the samples of frame t: frames t - 1, t and t + 1 reach them
    envelope = torch.zeros(c.hop)
    for i in range(t - 1, t + 2):
        offset = t * c.hop - (i * c.hop - pad)
        for j in range(c.hop):
            if 0 <= offset + j < c.istft_fft:
                envelope[j] += steps["window"][offset + j] ** 2
    stop = frame_of["t"][1:]
    # the first voiced frame after the stop: the start of the vowel of "steps"
    vowel_start = next(i for i in range(stop[1] + stop[2], total) if condition[0, i, 1] > 0.5)
    data = {
        "version": VERSION,
        "release": RELEASE["tag"],
        "sentence": SENTENCE,
        "word": WORD,
        "settings": {
            "sample_rate": c.sample_rate,
            "hop": c.hop,
            "window": c.istft_fft,
            "bins": head.bins,
            "bin_hz": bin_hz,
            "channels": c.channels,
            "condition": 3,
            "head_channels": c.head_channels,
            "head_inner": c.head_inner,
            "head_blocks": c.head_blocks,
            "head_kernel": c.head_kernel,
            "harmonic_limit_hz": round(c.harmonic_limit * c.sample_rate, 1),
            "fade_octaves": c.source_fade,
            "fade_end_hz": round(c.harmonic_limit * 2 ** c.source_fade * c.sample_rate, 1),
            "input_band_first_bin": int(torch.nonzero(input_band)[0]),
            "output_band_first_bin": int(torch.nonzero(output_band)[0]),
            "magnitude_clamp": 6.0,
            "field_first": int(field[0]),
            "field_last": int(field[-1]),
        },
        "view": [first, last],
        "tokens": [{"symbol": s, "start": a, "frames": n} for s, a, n in word_frames(p)],
        "frames": {
            "vowel": t,
            "s": frame_of["s"][0],
            "t": frame_of["t"][0],
            "stop": [stop[1], stop[1] + stop[2]],
            "stop_vowel": vowel_start,
        },
        "curves": {
            "f0": [round(float(h), 1) if v > 0.5 else None for h, v in zip(f0, condition[0, :, 1])],
            "energy": rounded(condition[0, :, 2], 2),
            "peak": rounded(steps["wave"].reshape(-1, c.hop).abs().amax(-1), 3),
            "peak_harmonic": rounded(steps["wave_harmonic"].reshape(-1, c.hop).abs().amax(-1), 3),
            "peak_aperiodic": rounded(steps["wave_aperiodic"].reshape(-1, c.hop).abs().amax(-1), 3),
            # the mean aperiodic and harmonic magnitude of each frame (over the bins)
            "aperiodic_level": rounded(steps["noisy"].abs().mean(-1), 4),
            "harmonic_level": rounded(steps["harmonic"].abs().mean(-1), 4),
            "reach": rounded(profile / profile.max(), 4),
        },
        "input": {
            "frame": t,
            # frames t - 3 .. t + 3: the 192 body values and the 3 condition values of each
            "hidden": rounded(steps["hidden"][t - 3:t + 4], 3),
            "condition": rounded(steps["condition"][t - 3:t + 4], 3),
            "embedded": rounded(steps["embedded"][t], 3),
            "source_in": rounded(steps["source_in"][t], 3),
            "block_input": rounded(steps["block_input"][t], 3),
        },
        "source": {
            "frame": t,
            "f0": round(float(f0[t]), 2),
            "samples": rounded(steps["source"][max(0, t * c.hop - pad):t * c.hop - pad + c.istft_fft], 4),
            "magnitude": rounded(steps["source_spectrum"][t].abs(), 3),
            "feature_log_magnitude": rounded(steps["features"][t, :head.bins], 3),
            "feature_cos": rounded(steps["features"][t, head.bins:2 * head.bins], 3),
            "feature_sin": rounded(steps["features"][t, 2 * head.bins:], 3),
        },
        "block": {
            "frame": t,
            "kernel": c.head_kernel,
            # one block (the first): the 256 channels of the frame after each step
            "input": rounded(steps["block_input"][t], 3),
            "input_neighbours": rounded(steps["block_input"][t - 3:t + 4], 3),
            "depthwise_weight": rounded(head.blocks[0].depthwise.weight[:, 0], 4),
            "depthwise_bias": rounded(head.blocks[0].depthwise.bias, 4),
            "depthwise": rounded(steps["depthwise"][t], 3),
            "normed": rounded(steps["normed"][t], 3),
            "inner": rounded(steps["inner"][t], 3),   # the 768 values before the GELU
            "expanded": rounded(steps["expanded"][t], 3),   # and after it
            "projected": rounded(steps["projected"][t], 3),
            "gamma": rounded(head.blocks[0].gamma, 4),
            "change": rounded(steps["change"][t], 4),
            "output": rounded(block[0, t], 3),
        },
        "blocks": {
            "frame": t,
            "gamma_mean_abs": [round(float(b.gamma.detach().abs().mean()), 4) for b in head.blocks],
            # the 256 channels of the frame after the last block
            "last_output": rounded(block[-1, t], 3),
            # |change| / |input| of the frame in each block
            "relative_change": [round(float((block[i, t] - previous[i, t]).norm() / previous[i, t].norm()), 4)
                                for i in range(len(head.blocks))],
        },
        "output": {"vowel": frame(t), "next": frame(t + 1), "s": frame(frame_of["s"][0]),
                   "t": frame(frame_of["t"][0])},
        "harmonic": {
            "number": HARMONIC,
            "this": phasors(t, harmonic_bin),
            "next": phasors(t + 1, harmonic_bin),
            "high": phasors(t, high_bin),
            "high_next": phasors(t + 1, high_bin),
            "source_step": round(2 * math.pi * HARMONIC * float(f0[t]) * c.hop / c.sample_rate, 4),
        },
        "noise": {
            "frame": t,
            "samples": rounded(time_noise(t * c.hop - pad, c.istft_fft), 4),
            "row_magnitude": rounded(steps["noise"][t].abs(), 3),
            "row_angle": rounded(torch.angle(steps["noise"][t]), 3),
        },
        "istft": {
            "frames": windows,
            "envelope": rounded(envelope, 5),
            "output_start": t * c.hop,
            "output": rounded(steps["wave"][t * c.hop:(t + 1) * c.hop], 5),
        },
        "stop": {
            # the wave from 4 frames before the stop to 6 frames after its vowel starts
            "start": (stop[1] - 4) * c.hop,
            "samples": rounded(steps["wave"][(stop[1] - 4) * c.hop:(vowel_start + 6) * c.hop], 3),
        },
    }
    clips = {name: steps[key][first * c.hop:last * c.hop].numpy()
             for name, key in (("whole", "wave"), ("harmonic", "wave_harmonic"), ("aperiodic", "wave_aperiodic"))}
    return data, clips


def make(release=None, json_file=None, samples=None):
    """Run the release on SENTENCE; write the JSON and the clips. Returns the JSON."""
    from .release import load

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model = load(release_dir() if release is None else Path(release))
    batch = tokens({"main": SENTENCE})["main"]
    p = plan(model, batch)
    spans = word_frames(p)
    data, clips = collect(model, p, pick_frames(spans))
    if json_file:
        Path(json_file).write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
    if samples:
        out = Path(samples)
        files = {}
        for name, audio in clips.items():
            write_wav(out / f"head-{name}.wav", audio)
            files[f"head-{name}.wav"] = file_sha256(out / f"head-{name}.wav")
        manifest = {
            "version": VERSION,
            "checkpoint": {"release": RELEASE["tag"], "files": RELEASE["files"]},
            "sentence": SENTENCE,
            "frames": data["view"],
            "sample_rate": model.config.sample_rate,
            "hop": model.config.hop,
            "torch": torch.__version__,
            "threads": 1,
            "files": files,
        }
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description="Write the real values of the head for the video (issue #133)")
    parser.add_argument("--release", type=Path, help="A folder with model.safetensors and config.json "
                                                     "(default: the pinned release, downloaded to exports/)")
    parser.add_argument("--json", type=Path, help="Write the values to this JSON file")
    parser.add_argument("--samples", type=Path, help="Write the three clips and manifest.json to this folder")
    args = parser.parse_args(argv)
    data = make(args.release, args.json, args.samples)
    print(f"frame {data['frames']['vowel']} of {data['sentence']!r}", file=sys.stderr)


if __name__ == "__main__":
    main()
