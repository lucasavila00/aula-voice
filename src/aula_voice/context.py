"""Kokoro v1.0's PL-BERT: a frozen text context encoder for the student (`Config.context`, issue #143).

PL-BERT (https://github.com/yl4579/PL-BERT, MIT) is an ALBERT that was trained on phoneme tokens to predict
the words and the masked phonemes of a sentence. Kokoro v1.0 (Apache-2.0) uses it on the same token table as
the student, with its own fine-tuned weights. Its output for each token holds the context of the sentence:
the student's own text encoder sees only the tokens of a few words around each token.

The weights come from Kokoro's pinned ONNX file (`data/kokoro/model.onnx`, `pins.KOKORO_FILES`): 12 passes of
one shared layer, 768 wide, 12 heads, 2,048 inner, embeddings of 128. The student never trains them.
"""

import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

WIDTH, HEADS, INNER, EMBEDDING, PASSES, POSITIONS = 768, 12, 2048, 128, 12, 512
EPS = 1e-12


def gelu_tanh(x):
    return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x.pow(3))))


class PLBert(nn.Module):
    """ALBERT: token ids [B, N] and a token mask [B, N] to states [B, N, 768]."""

    def __init__(self, vocab_size):
        super().__init__()
        self.words = nn.Embedding(vocab_size, EMBEDDING)
        self.positions = nn.Embedding(POSITIONS, EMBEDDING)
        self.token_type = nn.Parameter(torch.zeros(EMBEDDING))
        self.embedding_norm = nn.LayerNorm(EMBEDDING, eps=EPS)
        self.mapping = nn.Linear(EMBEDDING, WIDTH)
        self.query, self.key, self.value, self.dense = (nn.Linear(WIDTH, WIDTH) for _ in range(4))
        self.attention_norm = nn.LayerNorm(WIDTH, eps=EPS)
        self.ffn, self.ffn_output = nn.Linear(WIDTH, INNER), nn.Linear(INNER, WIDTH)
        self.output_norm = nn.LayerNorm(WIDTH, eps=EPS)
        self.requires_grad_(False)

    def train(self, mode=True):
        return super().train(False)   # frozen: no dropout either

    def forward(self, tokens, mask):
        b, n = tokens.shape
        x = self.words(tokens) + self.positions(torch.arange(n, device=tokens.device))[None] + self.token_type
        x = self.mapping(self.embedding_norm(x))
        keep = mask[:, None, None, :]
        for _ in range(PASSES):
            q, k, v = (f(x).view(b, n, HEADS, WIDTH // HEADS).transpose(1, 2) for f in (self.query, self.key, self.value))
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=keep)
            x = self.attention_norm(x + self.dense(y.transpose(1, 2).reshape(b, n, WIDTH)))
            x = self.output_norm(x + self.ffn_output(gelu_tanh(self.ffn(x))))
        return x * mask[..., None]


# Names in Kokoro's ONNX file: the biases and norms by name, the matrices ([in, out]) by the MatMul node
# that reads them.
PREFIX = "encoder.bert."
LAYER = "encoder.albert_layer_groups.0.albert_layers.0."
NAMED = {
    "words.weight": "embeddings.word_embeddings.weight",
    "positions.weight": "embeddings.position_embeddings.weight",
    "embedding_norm.weight": "embeddings.LayerNorm.weight", "embedding_norm.bias": "embeddings.LayerNorm.bias",
    "mapping.bias": "encoder.embedding_hidden_mapping_in.bias",
    **{f"{m}.bias": f"{LAYER}attention.{m}.bias" for m in ("query", "key", "value", "dense")},
    "attention_norm.weight": f"{LAYER}attention.LayerNorm.weight", "attention_norm.bias": f"{LAYER}attention.LayerNorm.bias",
    "ffn.bias": f"{LAYER}ffn.bias", "ffn_output.bias": f"{LAYER}ffn_output.bias",
    "output_norm.weight": f"{LAYER}full_layer_layer_norm.weight", "output_norm.bias": f"{LAYER}full_layer_layer_norm.bias",
}
LAYER_NODE = "/encoder/bert/encoder/albert_layer_groups.0/albert_layers.0/"
MATMULS = {
    "mapping.weight": "/encoder/bert/encoder/embedding_hidden_mapping_in/MatMul",
    **{f"{m}.weight": f"{LAYER_NODE}attention/{m}/MatMul" for m in ("query", "key", "value", "dense")},
    "ffn.weight": f"{LAYER_NODE}ffn/MatMul", "ffn_output.weight": f"{LAYER_NODE}ffn_output/MatMul",
}


def kokoro_weights(onnx_path: Path) -> dict:
    """PLBert's state dict, read from Kokoro's ONNX file."""
    import onnx
    from onnx import numpy_helper

    graph = onnx.load(str(onnx_path)).graph
    tensors = {t.name: t for t in graph.initializer}
    nodes = {n.name: n for n in graph.node}
    state = {k: torch.from_numpy(numpy_helper.to_array(tensors[PREFIX + v]).copy()) for k, v in NAMED.items()}
    for k, node in MATMULS.items():
        state[k] = torch.from_numpy(numpy_helper.to_array(tensors[nodes[node].input[1]]).T.copy())
    state["token_type"] = torch.from_numpy(
        numpy_helper.to_array(tensors[PREFIX + "embeddings.token_type_embeddings.weight"])[0].copy())
    return state
