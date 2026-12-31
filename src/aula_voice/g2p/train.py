"""Train the G2P of one language.

    .venv/bin/python -m aula_voice.g2p.train --data <data>/en-GB --out <run folder>

- The whole set is in the memory of the device, as bytes. A batch has sentences of about the same length, up to
  `--batch-slots` output slots with the padding.
- The loss is CTC. It is in 32-bit numbers, the rest is in fp16 on a GPU.
- The run saves at SIGTERM, every `--save-minutes` and at the end. It goes on by itself from the last save in `--out`.
  The last two saves stay, and a milestone stays every `--milestone-every` steps.
- `--start <checkpoint>` gives a new run the weights of another run, for example to learn a few new rows with a lower
  `--learning-rate`. The set must have the same characters and symbols, but it can also have the hyphen, which starts from the
  space (`with_hyphen`). The steps count from 0.
- A loss that is not a finite number stops the run.
- `metrics.jsonl` has the errors on the held-out words and on the held-out sentences: they are two different things.
  Unseen words show how well the model spells out a new word. Unseen sentences show how well it knows the
  dictionary, and how well it uses the context.
"""

import argparse
import contextlib
import dataclasses
import json
import math
import signal
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ..pretrain import atomic_save, checkpoints, learning_rate, pick_precision
from .choice import HYPHEN, Shape
from .evaluate import errors, heteronyms, mixes, outputs, read
from .model import BLANK, G2P, Codec, Config, save_model, slots

EVALUATION_SETS = ("words", "names", "new_words", "new_names", "sentences", "technical", "numbers", "letters", "corrections", "aula", "hard", "heteronyms")
FREE = {"data", "out", "steps", "device", "precision", "save_minutes", "log_every", "evaluate_every", "evaluate_rows",
        "milestone_every", "reserve_gb", "loops"}  # `loops` is in the configuration of the model


class Rows:
    """The training set as one array of bytes for the texts and one for the phonemes, on the device."""

    def __init__(self, rows: list[dict], config: Config, device: torch.device, repeats: dict[str, int]):
        codec = Codec(config)
        texts = [codec.encode(row["text"]) for row in rows]
        labels = [codec.encode_symbols(row["ipa"]) for row in rows]
        slot_counts = np.array([1, *map(slots, config.characters)])
        self.slots = np.array([slot_counts[text].sum() for text in texts])
        self.device = device
        self.repeats = np.array([repeats.get(row["source"], 1) for row in rows])
        self.text, self.text_start, self.text_length = self._pack(texts)
        self.label, self.label_start, self.label_length = self._pack(labels)

    def _pack(self, arrays: list[np.ndarray]):
        lengths = np.array([len(a) for a in arrays])
        starts = np.concatenate(([0], np.cumsum(lengths)[:-1]))
        return tuple(torch.from_numpy(a).to(self.device) for a in (np.concatenate(arrays), starts, lengths))

    def _gather(self, flat, starts, lengths, rows):
        length = lengths[rows]
        place = torch.arange(int(length.max()), device=self.device)[None]
        inside = place < length[:, None]
        return torch.where(inside, flat[(starts[rows][:, None] + place).clamp_max(len(flat) - 1)], 0).long(), length

    def batch(self, rows: np.ndarray):
        """(characters, lengths, labels, label lengths) of these rows."""
        rows = torch.from_numpy(rows).to(self.device)
        return (*self._gather(self.text, self.text_start, self.text_length, rows),
                *self._gather(self.label, self.label_start, self.label_length, rows))

    def epoch(self, seed: int, number: int, budget: int) -> list[np.ndarray]:
        """The batches of an epoch: every row, in batches of about the same length, in a random order."""
        rng = np.random.default_rng((seed, number))
        rows = np.repeat(np.arange(len(self.slots)), self.repeats)
        rows = rows[np.argsort(self.slots[rows] * rng.uniform(0.95, 1.05, len(rows)), kind="stable")]
        longest = np.maximum.accumulate(self.slots[rows])
        batches, start = [], 0
        while start < len(rows):
            # The batch grows while its rows, each as long as its longest, fit in the budget.
            ends = np.arange(start + 1, min(start + budget // int(longest[start]) + 1, len(rows)) + 1)
            fits = int(np.searchsorted((ends - start) * longest[ends - 1], budget, side="right"))
            stop = start + max(fits, 1)
            batches.append(rows[start:stop])
            start = stop
        return [batches[n] for n in rng.permutation(len(batches))]


LOWER = 2.0


def with_hyphen(weights: dict[str, torch.Tensor], symbols: list[str]) -> dict[str, torch.Tensor]:
    """The weights of a model with `symbols` and then the hyphen, from those of a model with only `symbols`. The hyphen has the weights of
    the space and a score that is `LOWER`, so the model gives the same output as before."""
    space = symbols.index(" ") + 1
    weight, bias = weights["out.weight"], weights["out.bias"]
    return {**weights, "out.weight": torch.cat((weight, weight[space : space + 1])), "out.bias": torch.cat((bias, bias[space : space + 1] - LOWER))}


class Trainer:
    def __init__(self, args, log=print):
        self.args, self.log = args, log
        manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
        self.config = Config(characters=manifest["characters"], symbols=manifest["symbols"], channels=args.channels,
                             feedforward=4 * args.channels, layers=args.layers, loops=args.loops, dropout=args.dropout)
        self.device = torch.device(args.device)
        self.precision = pick_precision(args.precision, self.device)
        if self.device.type == "cuda":  # the desktop uses the same card
            total = torch.cuda.get_device_properties(self.device).total_memory
            torch.cuda.set_per_process_memory_fraction(1 - args.reserve_gb * 2**30 / total)  # of the current device
            torch.backends.cuda.matmul.allow_tf32 = True
        torch.manual_seed(args.seed)
        self.rows = Rows(read(args.data / "train.jsonl"), self.config, self.device,
                         {"word": args.word_repeats, "letters": args.letter_repeats, "corrected": args.letter_repeats})
        self.sets = {name: read(path)[: args.evaluate_rows] for name in EVALUATION_SETS
                     if (path := args.data / f"{name}.jsonl").exists()}
        self.model = G2P(self.config).to(self.device)
        if args.start:
            state = torch.load(args.start, map_location="cpu", weights_only=True)
            before = Config(**state["config"])
            if [*before.symbols, HYPHEN] == self.config.symbols:
                state["model"] = with_hyphen(state["model"], before.symbols)
                before = dataclasses.replace(before, symbols=self.config.symbols)
            if before != self.config:
                raise SystemExit(f"{args.start} has other characters, symbols or sizes than the set in {args.data}")
            self.model.load_state_dict(state["model"])
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=args.learning_rate, betas=(0.9, 0.98),
                                           weight_decay=0.01)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda step: learning_rate(step, args.warmup, args.half_life))
        self.scaler = torch.amp.GradScaler(self.device.type, enabled=self.precision == "fp16")
        self.recipe = {k: v for k, v in vars(args).items() if k not in FREE}
        self.recipe["start"] = args.start and args.start.name
        self.recipe["data"] = manifest["files"]["train"]
        self.step, self.epoch, self.place, self.batches = 0, 0, 0, None
        self.resumed_from, self.saved = None, None
        args.out.mkdir(parents=True, exist_ok=True)
        self.resume()

    # --- checkpoints -----------------------------------------------------------------------------------

    def state(self) -> dict:
        cuda = self.device.type == "cuda"
        return {"config": dataclasses.asdict(self.config), "recipe": self.recipe, "step": self.step, "epoch": self.epoch,
                "place": self.place, "model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(), "scaler": self.scaler.state_dict(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(self.device) if cuda else None}

    def resume(self) -> None:
        for path in reversed(checkpoints(self.args.out)):
            state = torch.load(path, map_location="cpu", weights_only=True)
            changed = sorted(k for k in self.recipe if state["recipe"].get(k) != self.recipe[k])
            if changed or Config(**state["config"]) != self.config:
                raise SystemExit(f"{path} has other settings or data ({changed}). Use a new --out for a new run")
            self.model.load_state_dict(state["model"])
            self.optimizer.load_state_dict(state["optimizer"])
            self.scheduler.load_state_dict(state["scheduler"])
            if self.scaler.is_enabled() and state["scaler"]:
                self.scaler.load_state_dict(state["scaler"])
            self.step, self.epoch, self.place = state["step"], state["epoch"], state["place"]
            torch.set_rng_state(state["torch_rng"])
            if state["cuda_rng"] is not None and self.device.type == "cuda":
                torch.cuda.set_rng_state(state["cuda_rng"], self.device)
            self.resumed_from, self.saved = path.name, self.step
            return

    def save(self, milestone: bool) -> None:
        state = self.state()
        atomic_save(state, self.args.out / f"checkpoint-{self.step:08d}.pt")
        for old in checkpoints(self.args.out)[:-2]:
            old.unlink()
        if milestone:
            atomic_save(state, self.args.out / f"milestone-{self.step:08d}.pt")
        save_model(self.model, self.args.out / "g2p.safetensors")
        self.saved = self.step
        self.write({"event": "save", "step": self.step})

    # --- the loop --------------------------------------------------------------------------------------

    def next_batch(self):
        if self.batches is None:
            self.batches = self.rows.epoch(self.args.seed, self.epoch, self.args.batch_slots)
        rows = self.batches[self.place]
        self.place += 1
        if self.place == len(self.batches):
            self.epoch, self.place, self.batches = self.epoch + 1, 0, None
        return self.rows.batch(rows)

    def autocast(self):
        if self.precision == "fp32":
            return contextlib.nullcontext()
        return torch.autocast(self.device.type, dtype=torch.bfloat16 if self.precision == "bf16" else torch.float16)

    def train_step(self) -> tuple[torch.Tensor, int]:
        characters, lengths, labels, label_lengths = self.next_batch()
        self.optimizer.zero_grad(set_to_none=True)
        with self.autocast():
            logits, slots = self.model(characters, lengths)
        chances = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)
        loss = F.ctc_loss(chances, labels, slots, label_lengths, blank=BLANK, reduction="sum") / label_lengths.sum()
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.scaler.step(self.optimizer)  # with a scaler, a step with a gradient that is not finite is left out
        self.scaler.update()
        self.scheduler.step()
        self.step += 1
        return loss.detach(), len(characters)

    def evaluate(self) -> dict:
        self.model.eval()
        found, shape = {}, Shape(self.model.config.symbols)
        for name, rows in self.sets.items():
            with self.autocast():
                out = outputs(self.model, [row["text"] for row in rows])
            found[name] = {k: round(v, 5) for k, v in
                           errors([(o, row["ipa"]) for o, row in zip(out, rows, strict=True)], shape).items()}
            if places := heteronyms(rows, out).values():
                found[name]["reading_error"] = round(1 - sum(r for r, _ in places) / sum(n for _, n in places), 5)
                found[name]["mixes"] = mixes(rows, out, shape)
        self.model.train()
        return found

    def write(self, record: dict) -> None:
        with (self.args.out / "metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        self.log(json.dumps(record))

    def check(self, losses: list[torch.Tensor]) -> None:
        """Stop the run before a save when the training broke."""
        if losses and not math.isfinite(float(torch.stack(losses).sum())):
            raise FloatingPointError(f"the loss is not finite at step {self.step}; the last save is good")
        if self.scaler.is_enabled() and self.scaler.get_scale() < 1:
            raise FloatingPointError(f"the gradients are not finite at step {self.step}; the last save is good")

    def run(self) -> int:
        """0 at the end of the run, 1 after a stop signal."""
        args, stop = self.args, []
        previous = {s: signal.signal(s, lambda number, _: stop.append(signal.Signals(number).name))
                    for s in (signal.SIGTERM, signal.SIGINT)}
        self.write({"event": "start", "step": self.step, "resumed_from": self.resumed_from, "precision": self.precision,
                    "parameters": sum(p.numel() for p in self.model.parameters()), "rows": len(self.rows.slots)})
        last_save = window = time.monotonic()
        losses, sentences = [], 0
        self.model.train()
        try:
            while self.step < args.steps and not stop:
                loss, size = self.train_step()
                losses.append(loss)
                sentences += size
                ends = self.step == args.steps
                if self.step % args.log_every == 0 or ends:
                    mean = float(torch.stack(losses).mean())
                    seconds = time.monotonic() - window
                    record = {"step": self.step, "epoch": self.epoch, "loss": round(mean, 5),
                              "steps_per_second": round(len(losses) / seconds, 3),
                              "sentences_per_second": round(sentences / seconds, 1),
                              "learning_rate": self.optimizer.param_groups[0]["lr"]}
                    if self.device.type == "cuda":
                        record["max_memory_gb"] = round(torch.cuda.max_memory_reserved(self.device) / 2**30, 2)
                    self.write(record)
                    self.check(losses)
                    losses, sentences, window = [], 0, time.monotonic()
                if self.step % args.evaluate_every == 0 or ends:
                    began = time.monotonic()
                    self.write({"step": self.step, **self.evaluate()})
                    window += time.monotonic() - began
                milestone = self.step % args.milestone_every == 0
                if milestone or time.monotonic() - last_save > args.save_minutes * 60:
                    began = time.monotonic()
                    self.check(losses)
                    self.save(milestone)
                    last_save = time.monotonic()
                    window += last_save - began
            if self.saved != self.step:
                self.check(losses)
                self.save(milestone=False)
            if stop:
                self.write({"event": "stop", "step": self.step, "why": stop[0]})
            return 1 if stop else 0
        finally:
            for s, handler in previous.items():
                signal.signal(s, handler)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="the folder of one language, with manifest.json")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=40_000)
    p.add_argument("--channels", type=int, default=192)
    p.add_argument("--layers", type=int, default=5)
    p.add_argument("--loops", type=int, default=1, help="run the encoder layers this many times, with the same weights")
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--batch-slots", type=int, default=50_000)
    p.add_argument("--word-repeats", type=int, default=3, help="a word alone is short: it is in an epoch this many times")
    p.add_argument("--letter-repeats", type=int, default=1, help="the same for the made rows of letters and the rows with a corrected label")
    p.add_argument("--start", type=Path, help="a checkpoint of another run: this run starts from its weights")
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--warmup", type=int, default=1_000)
    p.add_argument("--half-life", type=float, default=7_000)
    p.add_argument("--seed", type=int, default=189)
    p.add_argument("--device", default="cuda")
    p.add_argument("--precision", choices=("auto", "fp32", "fp16", "bf16"), default="auto")
    p.add_argument("--reserve-gb", type=float, default=1.5, help="GPU memory that stays free for the desktop")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--evaluate-every", type=int, default=1_000)
    p.add_argument("--evaluate-rows", type=int, default=1_500)
    p.add_argument("--save-minutes", type=float, default=10)
    p.add_argument("--milestone-every", type=int, default=5_000)
    return p


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    return Trainer(args, log=lambda line: print(line, flush=True)).run()


if __name__ == "__main__":
    raise SystemExit(main())
