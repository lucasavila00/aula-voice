"""The language model of a voice with Config.text_states, as a release has it: ELECTRA-small, and the scale of its states.

aula_voice.meaning makes the states for the training with the transformers library. This is the same model with no such library:
one network from the pieces of the words to what each token of the voice gets. The release has its weights
(`text_model.*` of model.safetensors), the ONNX graph has it, and aula's engine has the same tensors.
"""

import json
from pathlib import Path

import torch
from torch import nn

CHANNELS, HEADS, INNER, LAYERS, PLACES = 256, 4, 1024, 12, 512
TAKEN = [6, 12]   # the blocks whose outputs, side by side, are the states of a piece
STATES = CHANNELS * len(TAKEN)
EPS = 1e-12


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(CHANNELS, 3 * CHANNELS)
        self.out = nn.Linear(CHANNELS, CHANNELS)

    def forward(self, x):
        q, k, v = (part.reshape(1, -1, HEADS, CHANNELS // HEADS).transpose(1, 2) for part in self.qkv(x).chunk(3, dim=-1))
        scores = torch.softmax(q @ k.transpose(-1, -2) / (CHANNELS // HEADS) ** 0.5, dim=-1)
        return self.out((scores @ v).transpose(1, 2).reshape(1, -1, CHANNELS))


class Block(nn.Module):
    """The norms are after each part, as in BERT."""

    def __init__(self):
        super().__init__()
        self.attention = Attention()
        self.norm1 = nn.LayerNorm(CHANNELS, eps=EPS)
        self.expand = nn.Linear(CHANNELS, INNER)
        self.project = nn.Linear(INNER, CHANNELS)
        self.norm2 = nn.LayerNorm(CHANNELS, eps=EPS)

    def forward(self, x):
        x = self.norm1(x + self.attention(x))
        return self.norm2(x + self.project(nn.functional.gelu(self.expand(x))))


class TextModel(nn.Module):
    """`vocabulary`: its pieces of words, a line for each."""

    def __init__(self, vocabulary, table=128):
        """`table`: the numbers of a piece in the table. ELECTRA-small has 128. SELECTRA small has CHANNELS, and so no layer `up`."""
        super().__init__()
        self.vocabulary = vocabulary
        self.tokens = nn.Embedding(len(vocabulary.splitlines()), table)
        self.places = nn.Embedding(PLACES, table)
        self.norm = nn.LayerNorm(table, eps=EPS)
        self.up = nn.Identity() if table == CHANNELS else nn.Linear(table, CHANNELS)
        self.blocks = nn.ModuleList(Block() for _ in range(LAYERS))
        self.register_buffer("mean", torch.zeros(STATES))
        self.register_buffer("scale", torch.ones(STATES))

    def forward(self, pieces, piece_words, words):
        """The states [1, N, STATES] of the tokens of one text. pieces [1, P]: the numbers of its pieces, with the start and the end.
        piece_words [1, P]: the word or the mark of each piece, from 1, and 0 for the start and the end. words [1, N]: that of each
        token, or 0. A token gets the mean of the pieces of its word."""
        place = torch.cumsum(torch.ones_like(pieces), 1) - 1
        x, taken = self.up(self.norm(self.tokens(pieces) + self.places(place))), []
        for number, block in enumerate(self.blocks, 1):
            x = block(x)
            if number in TAKEN:
                taken.append(x)
        own = ((words[:, :, None] == piece_words[:, None]) & (words[:, :, None] > 0)).to(x.dtype)
        count = own.sum(-1, keepdim=True)
        means = own @ torch.cat(taken, dim=-1) / count.clamp_min(1)
        return (means - self.mean) / self.scale * count.clamp_max(1)

    @classmethod
    def of(cls, folder, scale):
        """From the folder of the model of the transformers library, and the scale.pt of aula_voice.meaning."""
        from transformers import AutoConfig, AutoModel
        folder, scale = Path(folder), torch.load(scale, map_location="cpu", weights_only=True)
        config = AutoConfig.from_pretrained(folder, local_files_only=True)
        sizes = (config.hidden_size, config.num_attention_heads, config.intermediate_size, config.num_hidden_layers,
                 config.max_position_embeddings, config.layer_norm_eps, config.hidden_act, scale["layers"])
        if config.model_type != "electra" or sizes != (CHANNELS, HEADS, INNER, LAYERS, PLACES, EPS, "gelu", TAKEN):
            raise ValueError(f"{folder} has other sizes than ELECTRA-small: {json.dumps(sizes)}")
        theirs = AutoModel.from_pretrained(folder, local_files_only=True, dtype=torch.float32).state_dict()
        ours = {"tokens.weight": theirs["embeddings.word_embeddings.weight"], "mean": scale["mean"], "scale": scale["scale"],
                # A text is always of the type 0.
                "places.weight": theirs["embeddings.position_embeddings.weight"] + theirs["embeddings.token_type_embeddings.weight"][0]}
        for part in ("weight", "bias"):
            ours[f"norm.{part}"] = theirs[f"embeddings.LayerNorm.{part}"]
            if config.embedding_size != CHANNELS:
                ours[f"up.{part}"] = theirs[f"embeddings_project.{part}"]
            for n in range(LAYERS):
                old, new = f"encoder.layer.{n}", f"blocks.{n}"
                ours[f"{new}.attention.qkv.{part}"] = torch.cat([theirs[f"{old}.attention.self.{name}.{part}"] for name in ("query", "key", "value")])
                for name, other in (("attention.out", "attention.output.dense"), ("norm1", "attention.output.LayerNorm"),
                                    ("expand", "intermediate.dense"), ("project", "output.dense"), ("norm2", "output.LayerNorm")):
                    ours[f"{new}.{name}.{part}"] = theirs[f"{old}.{other}.{part}"]
        model = cls((folder / "vocab.txt").read_text(encoding="utf-8").rstrip("\n"), config.embedding_size)
        model.load_state_dict(ours)
        return model.eval()
