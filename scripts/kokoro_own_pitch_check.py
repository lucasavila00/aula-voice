"""Kokoro on a student's predicted pitch (issue #120): is Kokoro a good teacher on our pitch?

Kokoro renders the texts with the F0 curve and voicing that the student predicts on the set's durations (with
the #81 correction); Kokoro's durations, energy and voice stay. It also checks that the changed graph gives
Kokoro's own audio back when it gets Kokoro's own curve, and prints how far the student's pitch is from Kokoro's.
On 2026-12-06, with 23 @ 250k: round trip within 1e-5; median error 20-46 cents; the owner heard no
difference from normal Kokoro (no click, no metallic sound). So the clicks come from our head.

Usage: uv run --frozen python scripts/kokoro_own_pitch_check.py OUT_DIR CHECKPOINT COLUMN"""
import sys
import numpy as np
import torch
import soundfile
import onnx
import onnxruntime as ort
from pathlib import Path
from aula_voice import aula_text
from aula_voice.listen import student_from_checkpoint, join_batches
from aula_voice.data.kokoro import Kokoro, F0_TENSOR, FRAME, F0_HOP
out, ck, col = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
D = Path("data/kokoro")
ROWS={"0-inside-the-rust-engine":"Inside the Rust engine",
      "3-eight-steps-a-second":"It runs at twenty-four kilohertz, at about eight steps a second.",
      "4-hum-monitoring-monday":"Hmm. Monitoring Monday morning, Manny hummed a mellow melody.",
      "5-mama-made-lemon-jam":"Mama made lemon jam, and nine men may come along in June."}
kok = Kokoro(D, device="cuda", f0=True)
g = onnx.load(D / "model.onnx")
for n in g.graph.node:
    n.input[:] = ["f0_in" if i == F0_TENSOR else i for i in n.input]
g.graph.input.append(onnx.helper.make_tensor_value_info("f0_in", onnx.TensorProto.FLOAT, [1, "f0_frames"]))
sess = ort.InferenceSession(g.SerializeToString(), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
m = student_from_checkpoint(torch.load(ck, map_location="cpu", weights_only=True)).eval()
c = m.config
def speak(ids):
    ids = list(ids)
    audio, frames = kok(ids, 1.0)
    f0k = kok.last_f0
    t = torch.tensor([[0, *ids, 0]])
    with torch.no_grad():
        hidden, mask = m.encode(t, torch.tensor([t.shape[1]]), torch.tensor([0]))
        from aula_voice.data.durfix import correct
        dur = torch.tensor(correct([0, *ids, 0], frames * (FRAME // F0_HOP)))[None]
        fr, fmask, _, owner = m.expand(hidden, dur, mask, torch.tensor([0]))
        _, pred = m.predict_prosody(fr, fmask)
        own = pred.float().clone()
        vowel = m.vowel_tokens[t].gather(1, owner) & fmask
        own[..., 1] = torch.where(vowel, own[..., 1].clamp_min(2.0), own[..., 1])
        hard = m.hard_prosody(own)[0]
        f0 = (c.pitch_reference_hz * torch.exp(hard[:, 0])).clamp(c.f0_min, c.f0_max) * hard[:, 1]
    f0 = f0.numpy().astype(np.float32)
    assert len(f0) == len(f0k), (len(f0), len(f0k))
    style = kok.styles[min(len(ids), len(kok.styles)) - 1][None]
    wav = sess.run(["waveform"], {"input_ids": np.array([[0, *ids, 0]], dtype=np.int64), "style": style,
                                  "speed": np.array([1.0], dtype=np.float32), "f0_in": f0[None]})[0][0]
    same = sess.run(["waveform"], {"input_ids": np.array([[0, *ids, 0]], dtype=np.int64), "style": style,
                                   "speed": np.array([1.0], dtype=np.float32), "f0_in": f0k[None]})[0][0]
    print(f"  own-F0 round trip max diff {np.abs(same - audio).max():.2e}")
    v = (f0k > 10) & (f0 > 0)
    cents = 1200*np.log2(f0[v]/f0k[v])
    print(f"  signed mean cents {cents.mean():.0f}; best lag", min(range(-3,4), key=lambda L: np.median(np.abs(np.log(np.roll(f0,L)[v]/f0k[v])))))
    print(f"  frames {len(f0)}, voicing agree {np.mean((f0k > 10) == (f0 > 0)):.3f}, "
          f"median |cents| {np.median(np.abs(1200*np.log2(f0[v]/f0k[v]))):.0f}, p90 {np.percentile(np.abs(1200*np.log2(f0[v]/f0k[v])),90):.0f}")
    return wav
for r, batches in zip(ROWS, aula_text.token_batches(list(ROWS.values()))):
    print(r)
    soundfile.write(out / f"{r}--{col}.wav", join_batches(batches, speak), 24000)
