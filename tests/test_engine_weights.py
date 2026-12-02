import json
import struct

import numpy as np
import onnx
import torch

from aula_voice.config import Config
from aula_voice.engine_weights import convert, order, parameters
from aula_voice.export import export
from aula_voice.model import Student
from aula_voice.text import VOWEL_IDS


def test_the_weight_file_of_a_student_export(tmp_path):
    torch.manual_seed(0)
    model = Student(Config()).eval()
    path = export(model, tmp_path / "student.onnx")
    assert convert(path, tmp_path / "student.avw") == "student"
    data = (tmp_path / "student.avw").read_bytes()
    assert data[:4] == b"AVW1"
    length = struct.unpack("<I", data[4:8])[0]
    header = json.loads(data[8:8 + length])
    assert [name for name, _ in header["tensors"]] == order("student")
    assert header["config"] == {"vocab": 178, "voices": 1, "channels": 192, "head_blocks": 8}
    # Each linear weight is the PyTorch weight, transposed ([in, out]).
    params = parameters(onnx.load(str(path)))
    expected = model.state_dict()
    for name in ("model.encoder.blocks.0.attention.qkv.weight", "model.head.out.weight", "model.duration.out.weight"):
        assert np.array_equal(params[name], expected[name.removeprefix("model.")].numpy().T)
    # The tensors follow in order, each padded to 16 bytes; the last one is the vowel table.
    at = (8 + length + 15) // 16 * 16
    for name, shape in header["tensors"]:
        size = int(np.prod(shape))
        if name == "vowel_tokens":
            vowels = np.frombuffer(data, np.float32, size, at)
            assert sorted(np.nonzero(vowels)[0].tolist()) == VOWEL_IDS
        at += (size * 4 + 15) // 16 * 16
    assert at == len(data)
