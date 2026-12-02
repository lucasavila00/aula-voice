"""A fake training step of the student, to compare GPUs: random tokens, durations and target audio,
teacher-forced forward, duration + prosody + multi-resolution STFT losses, backward, AdamW.

    python scripts/gpu_step.py [--batch 16] [--seconds 10]

It has no discriminators, so it is faster than a real step of the adversarial phase. Use it to
compare GPUs with each other, not to predict a run's time.
"""

import argparse
import json
import time

import torch
import torch.nn.functional as F

from aula_voice.config import Config
from aula_voice.model import Student


def stft_loss(fake, real):
    loss = 0.0
    for fft, hop in ((512, 128), (1024, 256), (2048, 512)):
        window = torch.hann_window(fft, device=fake.device)
        a = torch.stft(fake, fft, hop, window=window, return_complex=True).abs()
        b = torch.stft(real, fft, hop, window=window, return_complex=True).abs()
        loss = loss + (a - b).norm() / b.norm().clamp_min(1e-5) + F.l1_loss(torch.log(a + 1e-5), torch.log(b + 1e-5))
    return loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--steps", type=int, default=30)
    args = parser.parse_args()
    device = "cuda"
    # bf16 only where it is native (compute capability 8.0 or later); the RTX 2070 only emulates it.
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    torch.manual_seed(0)
    c = Config()
    model = Student(c).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
    scaler = torch.amp.GradScaler(enabled=dtype == torch.float16)
    tokens_per_clip = int(args.seconds * c.sample_rate / c.hop) // 7
    frames = 7 * tokens_per_clip
    b = args.batch
    tokens = torch.randint(16, 170, (b, tokens_per_clip), device=device)
    durations = torch.full((b, tokens_per_clip), 7, device=device)
    lengths = torch.full((b,), tokens_per_clip, device=device)
    speakers = torch.zeros(b, dtype=torch.long, device=device)
    target = 0.1 * torch.randn(b, frames * c.hop, device=device)
    prosody_target = torch.randn(b, frames, 3, device=device)

    def step():
        with torch.autocast("cuda", dtype=dtype):
            hidden, mask = model.encode(tokens, lengths, speakers)
            predicted = model.duration(hidden, mask)[..., 0]
            expanded, frame_mask, _, _ = model.expand(hidden, durations, mask, speakers)
            prosody_hidden, prosody = model.predict_prosody(expanded, frame_mask)
            wave = model.decode(prosody_hidden, prosody_target, frame_mask)
            loss = (
                F.mse_loss(predicted.float(), torch.log1p(durations.float()))
                + F.l1_loss(prosody.float(), prosody_target)
                + stft_loss(wave.float(), target)
            )
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

    for _ in range(5):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for _ in range(args.steps):
        step()
    torch.cuda.synchronize()
    seconds = (time.perf_counter() - start) / args.steps
    print(
        json.dumps(
            {
                "gpu": torch.cuda.get_device_name(),
                "dtype": str(dtype),
                "batch": b,
                "clip_seconds": args.seconds,
                "step_seconds": round(seconds, 4),
                "steps_per_second": round(1 / seconds, 2),
                "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                "torch": torch.__version__,
            }
        )
    )


if __name__ == "__main__":
    main()
