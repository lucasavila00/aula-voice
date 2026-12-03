"""Compare pYIN and RMVPE on the first hour of a data set (issue #33), with CREPE as a third opinion.

    uv run --with torchcrepe --with matplotlib python scripts/pitch_compare.py \\
        --set data/sets/full --out runs/pitch-compare --hours 1 --crepe

The pYIN track is the stored label of the set (data/prosody.py). RMVPE (data/rmvpe.py) runs on the
stored 16-bit audio. With `--crepe`, CREPE (torchcrepe, "full", weighted argmax, periodicity above
0.21 is voiced) says which side it takes where the two disagree. The counts are in
data/compare.py. Writes to `--out`:
    metrics.json    the totals and shares, the time of each tracker, the settings
    clips.jsonl     the counts of each clip
    plots/          the f0 tracks over the spectrogram, for the clips with the most disagreement
                    and a few others, each with its audio (flac) for listening
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from aula_voice.config import Config
from aula_voice.data import compare as cmp
from aula_voice.data import rmvpe as rm
from aula_voice.data.build import from_pcm, iter_clips
from aula_voice.data.prosody import timed_prosody
from aula_voice.text import VOWEL_IDS

PYIN_LAG = -0.010  # pYIN's track is about 10 ms late (see the PR): read the others 10 ms earlier
CREPE_VOICED = 0.21
NAMES = ("pyin", "rmvpe")


def stored_track(labels, c: Config):
    labels = np.asarray(labels, np.float32)
    voiced = labels[:, 1] > 0.5
    return np.where(voiced, c.pitch_reference_hz * np.exp(labels[:, 0]), np.nan), voiced


def crepe_track(wave, frames, c: Config, device, shift=0.0):
    import librosa
    import torchcrepe

    audio = librosa.resample(np.asarray(wave, np.float32), orig_sr=c.sample_rate, target_sr=16000, res_type="soxr_hq")
    f0, periodicity = torchcrepe.predict(
        torch.from_numpy(audio)[None], 16000, hop_length=160, fmin=c.f0_min, fmax=c.f0_max, model="full",
        decoder=torchcrepe.decode.weighted_argmax, return_periodicity=True, batch_size=512, device=device, pad=True,
    )
    f0, periodicity = f0[0].cpu().numpy(), periodicity[0].cpu().numpy()
    return rm.to_frames(1200 * np.log2(f0 / 10.0), periodicity > CREPE_VOICED, frames, c, shift)


def plot(path, row, wave, tracks, c: Config, labels):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_fft, hop = 2048, 120  # 11.7 Hz bins, 5 ms steps
    spectrum = np.abs(np.fft.rfft(
        np.lib.stride_tricks.sliding_window_view(np.pad(wave, n_fft // 2), n_fft)[::hop] * np.hanning(n_fft), axis=1))
    freqs = np.fft.rfftfreq(n_fft, 1 / c.sample_rate)
    top = freqs <= 1000
    times = np.arange(spectrum.shape[0]) * hop / c.sample_rate
    frame_t = (np.arange(len(labels)) * c.hop + c.hop / 2) / c.sample_rate
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(16, 7), sharex=True, gridspec_kw={"height_ratios": [5, 1]})
    db = 20 * np.log10(spectrum[:, top].T + 1e-6)
    ax.pcolormesh(times, freqs[top], db, vmin=db.max() - 70, vmax=db.max(), cmap="Greys", shading="auto")
    style = {"pyin": ("tab:red", "o", 3.5), "rmvpe": ("tab:blue", "-", 1.6), "crepe": ("tab:green", "-", 0.9)}
    for name, (f0, voiced) in tracks.items():
        color, mark, size = style[name]
        y = np.where(voiced, f0, np.nan)
        if mark == "o":
            ax.plot(frame_t, y, "o", color=color, markersize=size, label=name, alpha=0.8)
        else:
            ax.plot(frame_t, y, mark, color=color, linewidth=size, label=name)
    ax.set_ylim(0, 1000)
    ax.set_ylabel("Hz")
    ax.legend(loc="upper right")
    ax.set_title(f"{row['id']}: {row['text'][:110]}", fontsize=10)
    for i, (name, (_, voiced)) in enumerate(tracks.items()):
        bx.fill_between(frame_t, i, i + 0.8 * voiced, step="mid", color=style[name][0], alpha=0.7)
    bx.set_yticks([0.4 + i for i in range(len(tracks))], list(tracks))
    bx.set_xlabel("seconds (bars: voiced)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("runs/pitch-compare"))
    p.add_argument("--hours", type=float, default=1.0, help="the first clips of the set, up to this")
    p.add_argument("--rmvpe", type=Path, default=Path("data/rmvpe"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--crepe", action="store_true", help="CREPE as a third opinion (needs torchcrepe)")
    p.add_argument("--plots", type=int, default=8)
    p.add_argument("--pyin-clips", type=int, default=100, help="clips to time pYIN on (one CPU)")
    args = p.parse_args()
    c = Config()
    torch.backends.cudnn.benchmark = False
    vowel_table = np.zeros(1 << 16, bool)
    vowel_table[VOWEL_IDS] = True
    tracker = rm.Rmvpe(args.rmvpe, args.device)
    (args.out / "plots").mkdir(parents=True, exist_ok=True)
    totals = {"as_labels": Counter(), "aligned": Counter()}
    per_clip, kept = [], []
    seconds = rmvpe_s = crepe_s = 0.0
    sync = torch.cuda.synchronize if args.device.startswith("cuda") else (lambda: None)
    for row, arrays in iter_clips(args.set):
        if seconds >= args.hours * 3600:
            break
        seconds += row["seconds"]
        wave = from_pcm(arrays["audio"])
        labels = np.asarray(arrays["prosody"], np.float32)
        frames = len(labels)
        pyin = stored_track(labels, c)
        sync()
        started = time.time()
        cents, voiced = rm.salience_to_cents(tracker.salience(wave))
        rmvpe = rm.to_frames(cents, voiced, frames, c)
        rmvpe_s += time.time() - started
        late = rm.to_frames(cents, voiced, frames, c, PYIN_LAG)
        vowel = np.repeat(vowel_table[np.asarray(arrays["ids"])], np.asarray(arrays["durations"]))
        counts = cmp.compare(pyin, rmvpe, vowel, labels[:, 2], NAMES)
        aligned = cmp.compare(pyin, late, vowel, labels[:, 2], NAMES)
        tracks = {"pyin": pyin, "rmvpe": rmvpe}
        if args.crepe:
            sync()
            started = time.time()
            crepe = crepe_track(wave, frames, c, args.device)
            sync()
            crepe_s += time.time() - started
            counts.update(cmp.referee(pyin, rmvpe, crepe, NAMES))
            aligned.update(cmp.referee(pyin, late, crepe_track(wave, frames, c, args.device, PYIN_LAG), NAMES))
            tracks["crepe"] = crepe
        cmp.add(totals["as_labels"], counts)
        cmp.add(totals["aligned"], aligned)
        per_clip.append({"id": row["id"], "source": row["source"], "seconds": row["seconds"], **counts})
        kept.append((row, tracks))
    # pYIN time: the same code as the pipeline, one process, on the first clips.
    cpu = audio = 0.0
    for number, (row, arrays) in enumerate(iter_clips(args.set)):
        if number == args.pyin_clips:
            break
        _, spent = timed_prosody(from_pcm(arrays["audio"]), len(arrays["prosody"]))
        cpu += spent
        audio += row["seconds"]
    result = {
        "set": str(args.set),
        "clips": len(per_clip),
        "hours": round(seconds / 3600, 4),
        "as_labels": cmp.summary(totals["as_labels"], NAMES),
        "aligned_10ms": cmp.summary(totals["aligned"], NAMES),
        "time": {
            "rmvpe_gpu_s_per_audio_hour": round(rmvpe_s / seconds * 3600, 1),
            "rmvpe_x_real_time": round(seconds / rmvpe_s, 1),
            "crepe_full_gpu_s_per_audio_hour": round(crepe_s / seconds * 3600, 1) if crepe_s else None,
            "pyin_cpu_s_per_audio_hour": round(cpu / audio * 3600, 1) if cpu else None,
            "pyin_x_real_time_one_cpu": round(audio / cpu, 1) if cpu else None,
            "gpu": torch.cuda.get_device_name(0) if args.device.startswith("cuda") else None,
        },
        "settings": {
            "rmvpe_voicing_threshold": rm.VOICING_THRESHOLD, "crepe_voiced_periodicity": CREPE_VOICED,
            "pyin_lag_s": PYIN_LAG, "gross_cents": cmp.GROSS_CENTS, "octave_tolerance_cents": cmp.OCTAVE_TOLERANCE,
            "jump_cents": cmp.JUMP_CENTS, "quiet_log_rms": cmp.QUIET_LOG_RMS,
        },
    }
    (args.out / "metrics.json").write_text(json.dumps(result, indent=1))
    (args.out / "clips.jsonl").write_text("".join(json.dumps(r) + "\n" for r in per_clip))
    print(json.dumps(result, indent=1))

    # The plots: the clips with the most pitch errors, the most voicing disagreement, and the first ones.
    import soundfile as sf

    def gross(r):
        return (r.get("octave", 0) + r.get("gross_other", 0)) / max(r["both_voiced"], 1)

    def voicing(r):
        return (r["pyin_only"] + r["rmvpe_only"]) / r["frames"]

    def missed(r):
        return (r["pyin_only_long"] + r["rmvpe_only_long"]) / r["frames"]

    def jumpy(r):
        return r["rmvpe_jumps"] / r["frames"]

    order = list(range(len(per_clip)))
    picks = []
    for label, key in (("pitch", gross), ("voicing", voicing), ("long-miss", missed), ("rmvpe-jumps", jumpy)):
        for i in sorted(order, key=lambda i: -key(per_clip[i]))[: max(1, args.plots // 5)]:
            if i not in [j for _, j in picks]:
                picks.append((label, i))
    for i in order[: max(1, args.plots // 5)]:
        if i not in [j for _, j in picks]:
            picks.append(("first", i))
    by_id = {r["id"]: r for r, _ in kept}
    waves = {}
    for row, arrays in iter_clips(args.set):
        if row["id"] in {per_clip[i]["id"] for _, i in picks}:
            waves[row["id"]] = (from_pcm(arrays["audio"]), np.asarray(arrays["prosody"]))
    for n, (label, i) in enumerate(picks, 1):
        clip = per_clip[i]
        wave, labels = waves[clip["id"]]
        name = f"{n:02d}-{label}-{clip['id']}"
        plot(args.out / "plots" / f"{name}.png", by_id[clip["id"]], wave, kept[i][1], c, labels)
        sf.write(args.out / "plots" / f"{name}.flac", wave, c.sample_rate)
    print(f"plots: {args.out / 'plots'}")


if __name__ == "__main__":
    main()
