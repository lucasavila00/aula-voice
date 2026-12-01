"""The Whisper screen: transcribe each clip and measure its word error rate against its text.

Both texts go through Whisper's English normalizer first (lower case, no punctuation, numbers as
digits, British and American spellings made the same), so "$250,000" and "250,000 dollars" match.
"""

import numpy as np

from .pins import WHISPER_REPO, WHISPER_REVISION

SAMPLE_RATE = 16000
# Whisper's normalizer keeps "ma'am" whole but splits "ma’am": make the quotes plain first.
QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})


def edit_distance(a: list[str], b: list[str]) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        previous, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (x != y))
    return row[-1]


def word_error_rate(reference: list[str], hypothesis: list[str]) -> float:
    if not reference:
        return 0.0 if not hypothesis else 1.0
    return edit_distance(reference, hypothesis) / len(reference)


class Whisper:
    def __init__(self, device: str = "cuda"):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        from transformers.utils import logging

        logging.set_verbosity_error()
        logging.disable_progress_bar()

        self.torch = torch
        self.device = device
        self.dtype = torch.float16 if device == "cuda" else torch.float32
        self.processor = WhisperProcessor.from_pretrained(WHISPER_REPO, revision=WHISPER_REVISION)
        self.model = (
            WhisperForConditionalGeneration.from_pretrained(WHISPER_REPO, revision=WHISPER_REVISION, dtype=self.dtype)
            .to(device)
            .eval()
        )

    def normalize(self, text: str) -> list[str]:
        return self.processor.tokenizer.normalize(text.translate(QUOTES)).split()

    def transcribe(self, waves: list[np.ndarray], sample_rate: int) -> list[str]:
        import librosa

        audio = [librosa.resample(w, orig_sr=sample_rate, target_sr=SAMPLE_RATE, res_type="soxr_hq") for w in waves]
        inputs = self.processor.feature_extractor(
            audio, sampling_rate=SAMPLE_RATE, return_tensors="pt", return_attention_mask=True
        )
        with self.torch.inference_mode():
            tokens = self.model.generate(
                inputs.input_features.to(self.device, self.dtype),
                attention_mask=inputs.attention_mask.to(self.device),
                num_beams=1,
                do_sample=False,
                max_new_tokens=200,
            )
        decoded = self.processor.batch_decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return [t.strip() for t in decoded]

    def screen(self, waves: list[np.ndarray], texts: list[str], sample_rate: int) -> list[tuple[str, float]]:
        """The transcript of each clip, and its word error rate against its text."""
        heard = self.transcribe(waves, sample_rate)
        return [(h, word_error_rate(self.normalize(t), self.normalize(h))) for h, t in zip(heard, texts)]
