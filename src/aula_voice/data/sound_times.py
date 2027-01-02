"""The time of each sound in a recording: the durations of the tokens, for a teacher that gives none (issue #143).

The forced aligner is `facebook/wav2vec2-xlsr-53-espeak-cv-ft` (Apache-2.0): a CTC model with eSpeak IPA
labels, 50 frames a second. Each Kokoro token with a sound of its own gets one label (`LABEL`: the
misaki letters of the diphthongs become their IPA pair, a vowel and its length mark ː become the long
label). The G2P of aula_voice.g2p writes a diphthong as two tokens (`PAIR`): the two get the one label of the
diphthong, and the second token shares its window as a length mark does. A Viterbi pass finds the best path through these labels (`viterbi`), so each sound gets a
start. Then `durations` turns the starts into windows of student frames (300 samples at 24 kHz), with
the rules of durfix.py for the edges and the marks:

1. **A sound** gets the frames from its start to the start of the next sound.
2. **The start.** The first sound starts where the forced aligner puts it, or up to 8 frames earlier where the
   sound is already loud (the first frame no more than 40 dB under the loudest frame), because CTC
   starts are late on onsets. Tokens before it with no sound (an open quote) get 1 frame each before
   it, and the start pad the silence before them.
3. **A pause inside a clip** (a space or a mark between two sounds): when the frames between the end
   of the sound before it and the start of the sound after it hold a quiet run (`PAUSE_DB` = 30 dB
   under the loudest frame: Ming often breathes in a pause, about 37 dB under the loudest frame) of
   `PAUSE_MIN` frames or more, the pause tokens get that run (the first mark gets
   all but 1 frame for each other pause token), the sound before ends where the run starts, and the
   sound after starts where the run ends. Else each pause token gets 1 frame, taken from the end of
   the sound before it.
4. **The end** (durfix rule 3). The sound decays to 40 dB under the loudest frame at frame E. The
   tokens after the last sound (the final mark) keep `DECAY` frames together, at least 1 each, before
   E; the last sound ends there; the end pad holds the silence after E. With no token after the last
   sound, it ends at E.
5. **Marks with no sound:** a stress mark gets a quarter of the window of its sound (at least 1
   frame), at its start, so a word starts with its stress mark; a length mark ː gets the second half of
   the window of its vowel.
6. **A hiss starts where it is heard** (issue #143: the CTC start of a fricative is near the peak of
   its hiss, late by up to 80 ms, and the hiss went to the word or pause before it). A fricative with
   a hiss (`HISS`: s z ʃ ʒ f θ ʧ ʤ) starts at the first frame of the run of hiss frames before its
   start of the forced aligner, back by `HISS_MAX` frames at most, and not before the start of the sound before it.
   A hiss frame (`hiss_db`) has its energy above 3 kHz no more than `HISS_DB` under the peak of the
   fricative's own hiss, at least `HISS_SHARE_DB` of its energy above 3 kHz (a vowel has most of
   its energy below), and is not quiet (rule 3's threshold, so silence is never a hiss). This is
   done before rule 3, so a pause never takes the hiss of the word after it, and the breath in a
   pause, weak above 3 kHz, stays in the pause.

7. **A hiss ends where it is heard**, and starts there after a pause (issue #192: the label of the sound after a hiss was 20 to 50 ms
   late, and that of a hiss after a pause 36 ms early). `hiss_run` finds the hiss at each millisecond. The sound after it starts at its
   end, or where its label was if that is earlier. Not for these:
   - a sound that has a hiss too: there is no border to find.
   - "p", "t" and "k": they start at their burst, and the closure before it is part of the sound before, as after a vowel.
   - a hiss with a pause after it: rule 3 has the border.

   The sets that are older than this rule do not have it (`has_hiss_end` reads that from a manifest). New labels for a voice that learned from
   such a set leave it out too (`hiss_end`): else each hiss gets shorter than the voice knows it.

Every token keeps at least 1 frame, and the windows cover all the frames of the clip.

The phoneme check: `distance` is the edit distance between the aligner's greedy labels and the
labels of the tokens, over the number of labels. A clip far from its tokens (a skipped or repeated
word, or a word that Ming says otherwise) is refused above `MAX_DISTANCE`.
"""

import numpy as np

from ..text import VOCAB
from .durfix import DECAY
from .phonevoice import CLASS, PAUSED, UNV, VOICED, ZERO_NEXT

ALIGNER_REPO = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"
ALIGNER_REVISION = "2c733782da5604684829819a5eb744c193fe9398"
CTC_RATE = 16000
CTC_HOP = 320  # samples at 16 kHz: 20 ms
STUDENT_PER_CTC = 1.6  # 20 ms / 12.5 ms
LOUD_DB = 40.0
PAUSE_DB = 30.0
PAUSE_MIN = 4  # frames: 50 ms
EARLY_START = 8  # frames: 100 ms
MAX_DISTANCE = 0.5
HISS = "szʃʒfθʧʤ"
HISS_HZ = 3000.0
HISS_DB = 12.0
HISS_SHARE_DB = -6.0  # a quarter of the energy above HISS_HZ
HISS_MAX = 16  # frames: 200 ms
HISS_MS = 8  # the window of rule 7
HISS_FAINT_DB = 45.0  # a hiss this far under the loudest place of the clip is not clear
BURST = "ptk"
FRAME_MS = 12.5

# A Kokoro token (misaki, British) -> the aligner's label. A token missing here keeps its own symbol
# when the aligner has it, else it gets "ə".
LABEL = {"A": "eɪ", "I": "aɪ", "W": "aʊ", "Y": "ɔɪ", "Q": "oʊ", "O": "oʊ", "a": "æ", "ᵊ": "ə", "ʧ": "tʃ",
         "ʤ": "dʒ", "r": "ɹ", "ɝ": "ɜː"}
# A vowel and the length mark after it -> one long label.
LONG = {"i": "iː", "ɔ": "ɔː", "u": "uː", "ɑ": "ɑː", "ɜ": "ɜː", "ɛ": "ɛː", "ə": "ɜː", "e": "eː", "o": "oː", "a": "aː"}
# Spanish (`language` "es"): the aligner has the symbols of the G2P but one, and a vowel is itself.
LABEL_ES = {"ʧ": "tʃ"}
# The labels that the aligner gives to one Spanish sound: the soft b, d and ɡ between vowels, the ways to say "ll", the two r, and a
# diphthong as one label. The symbol of the G2P gets the best of them (`one_sound`).
ONE_SOUND = {"es": {"b": ["β", "v"], "d": ["ð"], "ɡ": ["ɣ"], "ʝ": ["ʎ", "ɟ", "ʒ", "dʒ"], "ɾ": ["r"], "r": ["ɾ"], "e": ["ɛ", "eɪ"], "o": ["ɔ", "oɪ"],
                    "a": ["æ", "ɐ", "aɪ", "ai", "aʊ", "au"], "x": ["h", "χ", "ç"], "n": ["ŋ"], "s": ["θ", "z"], "i": ["ɪ"], "u": ["ʊ"]}}
# The two tokens of a diphthong (aula_voice.g2p) -> one label, the one of its misaki letter. The parts of /ɪə/ and
# /ʊə/ keep a label each, as in misaki's phonemes.
PAIR = {"eɪ": "eɪ", "aɪ": "aɪ", "aʊ": "aʊ", "ɔɪ": "ɔɪ", "əʊ": "oʊ", "ɛə": "ɛː"}
SYMBOL = {number: symbol for symbol, number in VOCAB.items()}
LENGTH = VOCAB["ː"]


def settings(language: str = "en", hiss_end: bool = True) -> dict:
    return {"rule": "forced alignment (issue #143)", **({"one_sound": ONE_SOUND[language]} if language in ONE_SOUND else {}),
            "aligner": {"repo": ALIGNER_REPO, "revision": ALIGNER_REVISION},
            "loud_db": LOUD_DB, "pause_db": PAUSE_DB, "pause_min_frames": PAUSE_MIN, "early_start_frames": EARLY_START,
            "decay_frames": DECAY, "max_distance": MAX_DISTANCE,
            "hiss": {"tokens": HISS, "above_hz": HISS_HZ, "db": HISS_DB, "share_db": HISS_SHARE_DB,
                     "max_frames": HISS_MAX, **({"end_window_ms": HISS_MS} if hiss_end else {})}}


def has_hiss_end(manifest: dict) -> bool:
    """Whether the labels of a set have rule 7."""
    return "end_window_ms" in manifest["settings"]["durations"]["hiss"]


def sounds(ids, vocab: dict, language: str = "en") -> tuple[list[int], list[int]]:
    """The positions of the tokens with a sound in `ids` (with the pads), and the aligner label of each."""
    ids = [int(i) for i in ids]
    positions, labels = [], []
    second = -1  # the second token of a diphthong has no sound of its own
    for k, token in enumerate(ids):
        if CLASS[token] not in (VOICED, UNV) or k in (0, second, len(ids) - 1):
            continue
        symbol = SYMBOL[token]
        if language == "es":
            positions.append(k)
            labels.append(vocab[LABEL_ES.get(symbol, symbol)])
            continue
        pair = PAIR.get(symbol + SYMBOL[ids[k + 1]])
        if pair in vocab:
            label, second = pair, k + 1
        elif k + 1 < len(ids) and ids[k + 1] == LENGTH and LONG.get(symbol) in vocab:
            label = LONG[symbol]
        else:
            label = LABEL.get(symbol, symbol)
        positions.append(k)
        labels.append(vocab[label] if label in vocab else vocab["ə"])
    return positions, labels


def viterbi(log_probs: np.ndarray, labels: list[int], blank: int = 0) -> list[tuple[int, int]] | None:
    """The best CTC path of `labels` through `log_probs` (frames, classes): the first and last frame
    of each label. None when the labels do not fit in the frames."""
    found = best_path(log_probs, labels, blank)
    return found and found[1]


def best_path(log_probs: np.ndarray, labels: list[int], blank: int = 0) -> tuple[float, list[tuple[int, int]]] | None:
    """The log probability of the best CTC path of `labels`, and the spans of `viterbi`."""
    frames, n = len(log_probs), len(labels)
    states = 2 * n + 1
    ext = np.full(states, blank, np.int64)
    ext[1::2] = labels
    need = n + sum(labels[i] == labels[i - 1] for i in range(1, n))
    if n == 0 or frames < need:
        return None
    skip = np.zeros(states, bool)  # may come from s - 2: a label after a different label
    skip[3::2] = np.asarray(labels[1:]) != np.asarray(labels[:-1])
    score = np.full(states, -np.inf)
    score[0], score[1] = log_probs[0, blank], log_probs[0, ext[1]]
    back = np.zeros((frames, states), np.int8)  # 0: stay, 1: from s - 1, 2: from s - 2
    for t in range(1, frames):
        one = np.concatenate([[-np.inf], score[:-1]])
        two = np.where(skip, np.concatenate([[-np.inf, -np.inf], score[:-2]]), -np.inf)
        best = np.stack([score, one, two])
        choice = best.argmax(0)
        score = best[choice, np.arange(states)] + log_probs[t, ext]
        back[t] = choice
    s = states - 1 if score[-1] >= score[-2] else states - 2
    if not np.isfinite(score[s]):
        return None
    total = float(score[s])
    path = np.empty(frames, np.int64)
    for t in range(frames - 1, -1, -1):
        path[t] = s
        s -= int(back[t, s])
    spans = [[-1, -1] for _ in range(n)]
    for t, s in enumerate(path):
        if s % 2:
            span = spans[s // 2]
            span[0] = t if span[0] < 0 else span[0]
            span[1] = t
    return total, [tuple(s) for s in spans]


def greedy_distance(log_probs: np.ndarray, labels: list[int], blank: int = 0) -> float:
    """The edit distance between the greedy labels of `log_probs` and `labels`, over len(labels)."""
    best = log_probs.argmax(-1)
    heard = [int(x) for k, x in enumerate(best) if x != blank and (k == 0 or x != best[k - 1])]
    row = list(range(len(heard) + 1))
    for i, x in enumerate(labels, 1):
        previous, row[0] = row[0], i
        for j, y in enumerate(heard, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (x != y))
    return row[-1] / max(len(labels), 1)


def _quiet_run(quiet: np.ndarray, start: int, end: int) -> tuple[int, int] | None:
    """The longest run of quiet frames in [start, end), if it has PAUSE_MIN frames or more."""
    best, run = None, None
    for t in range(start, end):
        if quiet[t]:
            run = (run[0], t + 1) if run else (t, t + 1)
            if best is None or run[1] - run[0] > best[1] - best[0]:
                best = run
        else:
            run = None
    return best if best and best[1] - best[0] >= PAUSE_MIN else None


def _window(b, a: int, z: int, sound: int, prefix: list[int], suffix: list[int]):
    """Fill `b` for one sound's window [a, z): its stress marks first (a quarter each, at least 1
    frame), then the sound, then its length marks or the second token of its diphthong (equal parts of the rest)."""
    share = max(1, (z - a) // 4)
    t = a
    for k in prefix:
        b[k] = t
        t += share
    b[sound] = t
    rest = z - t
    for i, k in enumerate(suffix, 1):
        b[k] = t + max(1, rest * i // (len(suffix) + 1))


def hiss_db(audio: np.ndarray, frames: int, sample_rate: int = 24000, hop: int = 300, n_fft: int = 1200) -> np.ndarray:
    """`(frames, 2)`: for each student frame, its energy above HISS_HZ in dB, and the share of its energy
    above HISS_HZ in dB. Frame t is centred on sample t * hop + hop / 2, as the energy of prosody.py."""
    import librosa

    side = (n_fft - hop) // 2
    wave = np.pad(np.asarray(audio, np.float32), (side, frames * hop - len(audio) + side))
    power = np.abs(librosa.stft(wave, n_fft=n_fft, hop_length=hop, center=False)) ** 2
    high = librosa.fft_frequencies(sr=sample_rate, n_fft=n_fft) >= HISS_HZ
    above, total = power[high].sum(0)[:frames] + 1e-10, power.sum(0)[:frames] + 1e-10
    return np.stack([10 * np.log10(above), 10 * np.log10(above / total)], axis=-1)


def envelopes(wave, sample_rate, window_ms, above):
    """(the energy above `above` Hz, all the energy), in dB, at each ms: a window of `window_ms` around it."""
    step, size = sample_rate // 1000, sample_rate * window_ms // 1000
    count = len(wave) // step
    padded = np.pad(np.asarray(wave, np.float64), (size // 2, size))
    pieces = np.lib.stride_tricks.sliding_window_view(padded, size)[::step][:count] * np.hanning(size)
    power = np.abs(np.fft.rfft(pieces, max(256, size))) ** 2
    high = np.fft.rfftfreq(max(256, size), 1 / sample_rate) >= above
    return tuple(10 * np.log10(p + 1e-8) for p in (power[:, high].sum(1), power.sum(1)))


def hiss_run(high, total, a, b, low, top):
    """(the first ms of the hiss of a sound, the ms after its last one), or None with no clear hiss. The sound is at [a, b), and its hiss is
    inside [low, top). `high`, `total`: `envelopes` above HISS_HZ. From its loudest place, a hiss goes on while its energy above HISS_HZ is no
    more than HISS_DB under that place, and is at least HISS_SHARE_DB of all its energy."""
    a, b, low, top = max(a, 0), min(b, len(high)), max(low, 0), min(top, len(high))
    if a >= b:
        return None
    share = high - total
    inside = np.where(share[a:b] >= HISS_SHARE_DB, high[a:b], -np.inf)
    if inside.max() < total.max() - HISS_FAINT_DB:
        return None
    peak = a + int(inside.argmax())
    first, last = peak, peak + 1
    while first > low and high[first - 1] >= high[peak] - HISS_DB and share[first - 1] >= HISS_SHARE_DB:
        first -= 1
    while last < top and high[last] >= high[peak] - HISS_DB and share[last] >= HISS_SHARE_DB:
        last += 1
    return first, last


def _hiss_starts(ids, positions: list[int], start: list[int], end: list[int], hiss: np.ndarray, quiet: np.ndarray):
    """Rule 6: move the start of each fricative with a hiss back to where its hiss is heard."""
    level, share = hiss[:, 0], hiss[:, 1]
    for j, here in enumerate(positions):
        if SYMBOL.get(int(ids[here]), "") not in HISS:
            continue
        a = start[j]
        peak = level[a:max(end[j], a + 1) + 1].max()
        lowest = max(start[j - 1] + 1 if j else 1, a - HISS_MAX)
        while (a - 1 >= lowest and level[a - 1] >= peak - HISS_DB and share[a - 1] >= HISS_SHARE_DB
               and not quiet[a - 1]):
            a -= 1
        start[j] = a


def durations(ids, spans: list[tuple[int, int]], positions: list[int], log_rms: np.ndarray,
              hiss: np.ndarray | None = None, fine: tuple | None = None) -> np.ndarray:
    """The duration of each token of `ids` (with the pads) in student frames, from the aligned
    `spans` (CTC frames) of the tokens at `positions`, the log RMS energy of each student frame and
    its energy above 3 kHz in dB (`hiss_db`; None: no rule 6). `fine`: that of each ms (`envelopes`; None: no rule 7)."""
    ids = np.asarray(ids, np.int64)
    n, frames = len(ids), len(log_rms)
    kind = CLASS[ids]
    db = np.asarray(log_rms, np.float64) * (20 / np.log(10))
    heard = np.flatnonzero(db > db.max() - LOUD_DB)
    quiet = db <= db.max() - PAUSE_DB
    onset, decay_end = int(heard[0]), int(heard[-1]) + 1
    start = [int(round(s * STUDENT_PER_CTC)) for s, _ in spans]
    end = [int(round((e + 1) * STUDENT_PER_CTC)) for _, e in spans]
    start[0] = min(start[0], max(onset, start[0] - EARLY_START))
    if hiss is not None:
        _hiss_starts(ids, positions, start, end, np.asarray(hiss, np.float64), quiet)
    names = [SYMBOL.get(int(ids[k]), "") for k in positions]
    runs = [None] * len(positions)
    if fine is not None:
        ms = [s * FRAME_MS for s in (*start, frames)]
        for j, name in enumerate(names):
            if name in HISS:
                runs[j] = hiss_run(*fine, round(ms[j]), round(ms[j + 1]), round(ms[max(j - 1, 0)]), round(ms[min(j + 2, len(ms) - 1)]))
    if runs[0]:
        start[0] = max(start[0], min(round(runs[0][0] / FRAME_MS), start[0] + HISS_MAX))
    sooner = list(start)   # rule 7: the starts with no pause before them
    for j in range(len(positions) - 1):
        if runs[j] and names[j + 1] not in HISS and names[j + 1] not in BURST:
            at = max(start[j] + 1, round(runs[j][1] / FRAME_MS))
            while at < start[j + 1] and quiet[at]:
                at += 1
            sooner[j + 1] = min(at, start[j + 1])
    b = np.zeros(n + 1, np.int64)  # b[k]: the first frame of token k; b[n]: the end
    b[n] = frames
    # Rule 2: before the first sound, the stress marks just before it are its prefix; the other
    # tokens get 1 frame each before it.
    first = positions[0]
    prefix = []
    k = first - 1
    while k >= 1 and kind[k] == ZERO_NEXT:
        prefix.insert(0, k)
        k -= 1
    for i, token in enumerate(range(1, k + 1)):
        b[token] = start[0] - k + i
    stops, prefixes, suffixes = [], [prefix], []
    for j, here in enumerate(positions):
        nxt = positions[j + 1] if j + 1 < len(positions) else n - 1
        between = list(range(here + 1, nxt))
        pause = [k for k in between if kind[k] == PAUSED]
        if j + 1 == len(positions):  # Rule 4: the end.
            suffix = [k for k in between if not pause or k < pause[0]]
            if pause:
                tail = list(range(pause[0], n - 1))
                keep = max(DECAY, len(tail))
                stop = decay_end - keep
                b[tail[0]] = stop
                for i, k in enumerate(tail[1:], 1):
                    b[k] = decay_end - len(tail) + i
            else:
                stop = decay_end
            b[n - 1] = decay_end
            stops.append(stop)
            suffixes.append(suffix)
            break
        if pause:  # Rule 3: a pause inside the clip.
            run = _quiet_run(quiet, min(end[j], start[j + 1]), start[j + 1])
            if run is not None:
                p0, p1 = run
                if runs[j + 1]:
                    p1 = max(p1, min(round(runs[j + 1][0] / FRAME_MS), p1 + HISS_MAX))
                start[j + 1] = p1
            else:
                p1 = start[j + 1] = sooner[j + 1]
                p0 = p1 - (pause[-1] - pause[0] + 1)
            middle = list(range(pause[0], pause[-1] + 1))
            b[middle[0]] = p0
            for i, k in enumerate(middle[1:], 1):
                b[k] = p1 - len(middle) + i
            suffix = [k for k in between if k < pause[0]]
            prefix = [k for k in between if k > pause[-1]]
            stop = p0
        else:
            suffix = [k for k in between if kind[k] != ZERO_NEXT]
            prefix = [k for k in between if kind[k] == ZERO_NEXT]
            stop = start[j + 1] = sooner[j + 1]
        stops.append(stop)
        suffixes.append(suffix)
        prefixes.append(prefix)
    for j, here in enumerate(positions):
        _window(b, start[j], stops[j], here, prefixes[j], suffixes[j])
    b[0] = 0
    # Every token keeps at least 1 frame: forward, then backward.
    for k in range(1, n):
        b[k] = max(b[k], b[k - 1] + 1)
    for k in range(n - 1, 0, -1):
        b[k] = min(b[k], b[k + 1] - 1)
    out = np.diff(b)
    if b[0] != 0 or out.min() < 1 or out.sum() != frames:
        raise ValueError(f"no valid windows: {n} tokens in {frames} frames")
    return out


class Aligner:
    """The pinned CTC aligner on `device`, for the phonemes of `language` ("en" or "es")."""

    def __init__(self, device: str = "cuda", language: str = "en", hiss_end: bool = True):
        import torch
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

        self.torch, self.device, self.language, self.hiss_end = torch, device, language, hiss_end
        self.features = Wav2Vec2FeatureExtractor.from_pretrained(ALIGNER_REPO, revision=ALIGNER_REVISION)
        self.model = Wav2Vec2ForCTC.from_pretrained(ALIGNER_REPO, revision=ALIGNER_REVISION).eval().to(device)
        import json

        from huggingface_hub import hf_hub_download

        self.vocab = json.loads(open(hf_hub_download(ALIGNER_REPO, "vocab.json", revision=ALIGNER_REVISION)).read())
        self.blank = self.vocab["<pad>"]

    def log_probs(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        import librosa

        wave = librosa.resample(np.asarray(audio, np.float32), orig_sr=sample_rate, target_sr=CTC_RATE)
        inputs = self.features(wave, sampling_rate=CTC_RATE, return_tensors="pt").input_values.to(self.device)
        with self.torch.no_grad():
            logits = self.model(inputs).logits[0].float()
        return self.torch.log_softmax(logits, -1).cpu().numpy()

    def __call__(self, ids, audio: np.ndarray, sample_rate: int, log_rms: np.ndarray):
        """(durations, distance), or (None, distance) when the tokens do not fit the audio."""
        if not sounds(ids, self.vocab, self.language)[0]:
            return None, 1.0
        return place(ids, self.vocab, self.log_probs(audio, sample_rate), audio, sample_rate, log_rms, self.blank, self.language,
                     self.hiss_end)


def one_sound(log_probs: np.ndarray, vocab: dict, language: str) -> np.ndarray:
    """`log_probs` with the labels of one sound as one label (`ONE_SOUND`): the symbol of the G2P gets the best of them."""
    out, same = log_probs.copy(), ONE_SOUND.get(language, {})
    for symbol, others in same.items():
        out[:, vocab[symbol]] = log_probs[:, [vocab[s] for s in (symbol, *others)]].max(1)
    for other in {o for others in same.values() for o in others} - set(same):
        out[:, vocab[other]] = -np.inf
    return out


def place(ids, vocab: dict, log_probs: np.ndarray, audio: np.ndarray, sample_rate: int, log_rms: np.ndarray,
          blank: int = 0, language: str = "en", hiss_end: bool = True):
    """What `Aligner` gives, from its `log_probs`."""
    positions, labels = sounds(ids, vocab, language)
    log_probs = one_sound(log_probs, vocab, language)
    distance = greedy_distance(log_probs, labels, blank)
    spans = viterbi(log_probs, labels, blank)
    if spans is None:
        return None, distance
    try:
        return durations(ids, spans, positions, log_rms, hiss_db(audio, len(log_rms), sample_rate),
                         envelopes(audio, sample_rate, HISS_MS, HISS_HZ) if hiss_end else None), distance
    except ValueError:
        return None, distance
