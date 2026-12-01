"""tiny-voca's head alone (the source-filter synthesizer, as its plain ONNX export computes it), with
random weights, for the speed check. Run it in tiny-voca's own environment:

    TINY_VOCA_FRONTEND=own <tiny-voca>/.venv/bin/python scripts/tiny_voca_head.py exports/speed/tiny-voca-head.onnx
"""

import sys

import torch
from torch import nn

from tiny_voca.config import Config
from tiny_voca.export import Exportable
from tiny_voca.model import TinyVoca


class HeadOnly(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.wrapper = Exportable(model, external_noise=False, optimized=False)

    def forward(self, hidden, f0):
        return self.wrapper._vocoder(hidden, f0, hidden.shape[1], None)


torch.manual_seed(0)
model = TinyVoca(Config()).eval()
inputs = (torch.randn(1, 50, 192), 120 + 20 * torch.rand(1, 50))
with torch.no_grad():
    torch.onnx.export(HeadOnly(model).eval(), inputs, sys.argv[1], input_names=["hidden", "f0"], output_names=["audio"],
                      dynamic_axes={"hidden": {1: "frames"}, "f0": {1: "frames"}, "audio": {1: "samples"}},
                      opset_version=17, do_constant_folding=True, dynamo=False)
print("wrote", sys.argv[1])
