"""Score the checkpoints of each run on one shared validation set, for the charts of the listening page.

Each run's training log has validation numbers from its own set and its own pitch labels, so the runs
cannot be compared with them. This script scores every run on the same clips, with the same reference,
and writes one row for each checkpoint to listen/shared/RUN.jsonl. A step that has a row is not scored
again (--force scores it again).

Run it with the code that loads all the checkpoints (the branch of run 5, PR #69 and later) and a GPU:

    cd /path/to/checkout-of-run-5 && PYTHONPATH=src python /path/to/aula-voice/scripts/shared_eval.py \\
        --sets /path/to/aula-voice/data/sets --listen /path/to/aula-voice/listen run5 runs/pods/run5/milestone-*.pt

The shared set: the validation clips of `full` and `full-011-kokoro-f0` with the same id, text, token
ids, durations and byte-equal audio, also equal in `full-rmvpe` and `full-011-kokoro-f0-phonevoice`
(419 clips). The reference for pitch and voicing is Kokoro's own F0 curve and the phoneme voicing of
`full-011-kokoro-f0-phonevoice` (issue #69).

The numbers of a row, for one checkpoint, in float32 and eval mode:
- mel and stft, as pretrain.py's validation, on Kokoro's durations, with the labels of the run's own set
  (runs 1 and 3: full; run 2: full-rmvpe; run 4: full-011-kokoro-f0; run 5: the phonevoice set;
  dur-smoke: full-012-kokoro-f0-phonevoice-durfix, the phonevoice set with corrected durations, issue
  #81: the same frames, so the same audio frames are compared).
  teacher_*: the acoustic stack gets the labels; predicted_*: it gets the model's own prosody, but the
  head still gets the labels (as in pretrain.py); free_*: the stack and the head both get the model's own
  prosody, as Student.synthesize (no labels at all).
- length_ratio: the predicted frames (Student.predict_durations) over Kokoro's frames, over all clips.
- pitch_error_cents: the mean |predicted pitch - Kokoro's F0| on the frames that the phoneme voicing
  calls voiced (the predicted pitch clamped as hard_prosody).
- voicing_accuracy: the share of frames where the voicing that the head gets (prediction > 0, or a vowel
  when the configuration has voiced_vowels) is the phoneme voicing. voicing_accuracy_raw: without the
  vowel rule (pretrain.py's voicing_accuracy).
- glide, smooth_glide, jitter, glide_median and jitter_median (docs/model.md, "The pitch stress test";
  listen_step.movement), over all clips: in each token window, on the frames that both curves call voiced
  (the student: its voicing and 50 to 600 Hz; Kokoro: the phoneme voicing and 50 to 600 Hz; 3 frames or
  more). Kokoro is 1. The keys that end in _f0: the same with Kokoro's F0 voicing (F0 > 10 Hz), as the
  stress test.
"""

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from listen_step import movement  # noqa: E402  (the same measures as the pitch stress test)

CENTS = 1200 / math.log(2)
F0_MIN, F0_MAX = 50.0, 600.0
MIN_FRAMES = 3
PHONEVOICE = "full-011-kokoro-f0-phonevoice"
KOKORO_F0 = "full-011-kokoro-f0"
SETS = ("full", "full-rmvpe", KOKORO_F0, PHONEVOICE)
DURFIX = "full-012-kokoro-f0-phonevoice-durfix"
OWN_SET = {"run1": "full", "run2": "full-rmvpe", "run3": "full", "run4": KOKORO_F0, "run5": PHONEVOICE,
           "dur-smoke": DURFIX}
MOVEMENT = ("glide", "smooth_glide", "jitter", "glide_median", "jitter_median")
KEYS = ("teacher_mel", "predicted_mel", "free_mel", "teacher_stft", "predicted_stft", "free_stft", "length_ratio",
        "pitch_error_cents", "voicing_accuracy", "voicing_accuracy_raw", *MOVEMENT, *(f"{k}_f0" for k in MOVEMENT))


def token_windows(durations, student, student_on, kokoro, kokoro_on):
    """The token windows of one clip for listen_step.movement: in each window, the frames voiced in both
    curves as (frame, student cents, Kokoro cents)."""
    both = np.asarray(student_on, bool) & np.asarray(kokoro_on, bool)
    token = np.repeat(np.arange(len(durations)), durations)
    windows = []
    for t in np.unique(token[both]):
        frames = np.flatnonzero(both & (token == t))
        windows.append(list(zip(frames.tolist(), student[frames].tolist(), kokoro[frames].tolist())))
    return windows


def in_range(log_pitch, reference_hz):
    hz = reference_hz * np.exp(log_pitch)
    return (hz >= F0_MIN) & (hz <= F0_MAX)


def raw(clips, i):
    row = clips.rows[i]
    a = clips.shards[row["shard"]]
    return (row["text"], np.asarray(a["ids"][slice(*row["tokens"])]), np.asarray(a["durations"][slice(*row["tokens"])]),
            np.asarray(a["audio"][slice(*row["audio"])]), np.asarray(a["prosody"][slice(*row["frames"])], np.float32))


def shared_clips(sets, extra=()):
    """({set: Clips}, {set: {clip id: index}}, [shared clip ids in the order of `full`]). `extra`: more
    sets to open, such as a set with corrected durations (issue #81); they do not change the shared
    clips, but each shared clip must be in them with the same text, ids and audio."""
    from aula_voice.config import Config
    from aula_voice.dataset import Clips

    opened = {}
    for name in SETS:
        kokoro = name in (KOKORO_F0, PHONEVOICE)
        opened[name] = Clips(sets / name, "validation", Config(voiced_vowels=not kokoro), preload=False,
                             pitch_labels="kokoro" if kokoro else "tracker")
    index = {name: {r["id"]: i for i, r in enumerate(c.rows)} for name, c in opened.items()}
    shared = []
    for clip_id, i in index["full"].items():
        text, ids, durations, audio, _ = raw(opened["full"], i)
        same = True
        for name in SETS[1:]:
            j = index[name].get(clip_id)
            if j is None:
                same = False
                break
            t, i2, d2, a2, _ = raw(opened[name], j)
            if (t != text or not np.array_equal(i2, ids) or not np.array_equal(d2, durations)
                    or a2.dtype != audio.dtype or a2.tobytes() != audio.tobytes()):
                same = False
                break
        if same:
            shared.append(clip_id)
    for name in extra:
        opened[name] = Clips(sets / name, "validation", Config(voiced_vowels=False, duration_labels="own-sound"),
                             preload=False, pitch_labels="kokoro")
        index[name] = {r["id"]: i for i, r in enumerate(opened[name].rows)}
        for clip_id in shared:
            t, i2, d2, a2, _ = raw(opened[name], index[name][clip_id])
            text, ids, durations, audio, _ = raw(opened["full"], index["full"][clip_id])
            if t != text or not np.array_equal(i2, ids) or a2.tobytes() != audio.tobytes() or d2.sum() != durations.sum():
                raise ValueError(f"{name}: clip {clip_id} is not the clip of the shared set")
    return opened, index, shared


def score(path, run, opened, index, shared, device, batch_size=8):
    """The numbers of one checkpoint (see the module text)."""
    import torch

    from aula_voice.config import Config
    from aula_voice.dataset import collate
    from aula_voice.pretrain import TrainingSystem

    state = torch.load(path, map_location="cpu", weights_only=True)
    config = Config.from_dict(state["config"])
    system = TrainingSystem(config)
    system.load_state_dict(state["system"])
    system.to(device).eval()
    m = system.model
    own, ref, f0set = opened[OWN_SET[run]], opened[PHONEVOICE], opened[KOKORO_F0]
    own_index = [index[OWN_SET[run]][c] for c in shared]
    order = sorted(range(len(shared)), key=lambda k: own.lengths[own_index[k]])
    totals = dict.fromkeys(("teacher_mel", "teacher_stft", "predicted_mel", "predicted_stft", "free_mel", "free_stft"),
                           0.0)
    frames_true = frames_predicted = 0
    error_sum, error_count, voiced_same, voiced_same_raw, frame_count = 0.0, 0, 0, 0, 0
    windows = {"phonemes": [], "f0": []}
    reference_hz = config.pitch_reference_hz
    with torch.no_grad():
        for start in range(0, len(order), batch_size):
            ks = order[start:start + batch_size]
            batch = collate([own[own_index[k]] for k in ks], device)
            for name, probability in (("teacher", 1.0), ("predicted", 0.0)):
                _, metrics, _ = system.objective(batch, probability, state["recipe"]["weights"])
                totals[f"{name}_mel"] += float(metrics["mel"]) * len(ks)
                totals[f"{name}_stft"] += float(metrics["stft"]) * len(ks)
            hidden, token_mask = m.encode(batch["tokens"], batch["token_lengths"], batch["speakers"])
            predicted = m.predict_durations(hidden, token_mask, batch["speeds"][:, None].float(), batch["tokens"]).sum(1)
            frames, frame_mask, lengths, owner = m.expand(hidden, batch["durations"], token_mask, batch["speakers"])
            prosody_hidden, prediction = m.predict_prosody(frames, frame_mask, batch["tokens"])
            prediction = prediction.float()
            vowel = m.vowel_tokens[batch["tokens"]].gather(1, owner) & frame_mask
            own_prosody = prediction.clone()
            own_prosody[..., 1] = torch.where(vowel, own_prosody[..., 1].clamp_min(2.0), own_prosody[..., 1])
            wave = m.decode(prosody_hidden, m.hard_prosody(own_prosody), frame_mask)
            stft, mel = system.spectral(wave, batch["wave"], lengths * config.hop)
            totals["free_mel"] += float(mel) * len(ks)
            totals["free_stft"] += float(stft) * len(ks)
            frames_true += int(lengths.sum())
            frames_predicted += int(predicted.sum())
            for b, k in enumerate(ks):
                n = int(lengths[b])
                _, _, durations, _, labels = raw(ref, index[PHONEVOICE][shared[k]])
                f0_labels = raw(f0set, index[KOKORO_F0][shared[k]])[4]
                if len(labels) != n:
                    raise ValueError(f"{shared[k]}: {len(labels)} label frames, {n} frames")
                pitch = prediction[b, :n, 0].clamp(-2.0, 1.5).cpu().numpy()
                on = (own_prosody[b, :n, 1] > 0).cpu().numpy()
                on_raw = (prediction[b, :n, 1] > 0).cpu().numpy()
                voiced = labels[:, 1] > 0.5
                error_sum += float(np.abs(pitch[voiced] - labels[voiced, 0]).sum()) * CENTS
                error_count += int(voiced.sum())
                voiced_same += int((on == voiced).sum())
                voiced_same_raw += int((on_raw == voiced).sum())
                frame_count += n
                student_on = on & in_range(pitch, reference_hz)
                windows["phonemes"] += token_windows(durations, pitch * CENTS, student_on, labels[:, 0] * CENTS,
                                                     voiced & in_range(labels[:, 0], reference_hz))
                windows["f0"] += token_windows(durations, pitch * CENTS, student_on, f0_labels[:, 0] * CENTS,
                                               (f0_labels[:, 1] > 0.5) & in_range(f0_labels[:, 0], reference_hz))
    return {**{k: v / len(shared) for k, v in totals.items()}, "length_ratio": frames_predicted / frames_true,
            "pitch_error_cents": error_sum / error_count, "voicing_accuracy": voiced_same / frame_count,
            "voicing_accuracy_raw": voiced_same_raw / frame_count, **movement(windows["phonemes"]),
            **{f"{k}_f0": v for k, v in movement(windows["f0"]).items()}, "step": int(state["step"]),
            "head": config.head}


def read_rows(path):
    if not path.is_file():
        return {}
    return {row["step"]: row for row in (json.loads(line) for line in path.read_text().splitlines() if line.strip())}


def main(argv=None):
    import torch

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", choices=sorted(OWN_SET))
    parser.add_argument("checkpoints", nargs="+", type=Path, help="milestone-XXXXXXXX.pt files")
    parser.add_argument("--sets", type=Path, required=True, help="the data/sets folder with the four sets")
    parser.add_argument("--listen", type=Path, required=True, help="the listen/ folder of aula-voice")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--force", action="store_true", help="score the steps that have a row again")
    args = parser.parse_args(argv)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out = args.listen / "shared" / f"{args.run}.jsonl"
    rows = read_rows(out)
    todo = [p for p in sorted(args.checkpoints)
            if args.force or int(p.stem.split("-")[-1]) not in rows]
    if not todo:
        return
    opened, index, shared = shared_clips(args.sets, [OWN_SET[args.run]] if OWN_SET[args.run] not in SETS else [])
    digest = hashlib.sha256(json.dumps(shared).encode()).hexdigest()[:16]
    print(f"shared set: {len(shared)} clips ({digest})", file=sys.stderr)
    for path in todo:
        began = time.time()
        result = score(path, args.run, opened, index, shared, torch.device(args.device))
        rows[result["step"]] = {"step": result["step"], "clips": len(shared), "shared_set": digest,
                                "labels": OWN_SET[args.run], "head": result["head"],
                                **{k: round(result[k], 5) for k in KEYS}}
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(json.dumps(rows[s], sort_keys=True) + "\n" for s in sorted(rows)))
        row = rows[result["step"]]
        print(f"{args.run} {result['step']}: mel {row['predicted_mel']:.3f}, cents {row['pitch_error_cents']:.1f}, "
              f"glide {row['glide']:.2f}, smooth glide {row['smooth_glide']:.2f}, jitter {row['jitter']:.2f} "
              f"({time.time() - began:.0f} s)", file=sys.stderr)


if __name__ == "__main__":
    main()
