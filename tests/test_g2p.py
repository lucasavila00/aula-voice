"""The G2P: the labels, the data, the model and the trainer (docs/g2p.md)."""

import json
import random
import re
import signal
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch

from aula_voice.g2p import evaluate, int8, train
from aula_voice.g2p.choice import Known, Shape, chance, choose, find
from aula_voice.g2p.data import alphabet, capitals, correct, family, hard_cases, letter_rows, mark_corrected, readings_frames
from aula_voice.g2p.frames import PLACES, Values, fill
from aula_voice.g2p.model import G2P, Codec, Config, fits, load_model, phonemes, save_model, slots
from aula_voice.g2p.sentences import label
from aula_voice.g2p.symbols import SYMBOLS, normalize_ipa, one_main_stress, right_shape
from aula_voice.g2p.words import _forms, spell

ROOT = Path(__file__).resolve().parents[1]


def entry(*readings, sure=True):
    return {"readings": [{"ipa": ipa, "pos": pos, "gloss": ""} for ipa, *pos in readings], "sure": sure, "derived": False}


DICTIONARY = {
    "cat": entry(("kˈæt", "noun")), "apple": entry(("ˈæpəl", "noun")), "sat": entry(("sˈæt", "verb")),
    "twenty": entry(("twˈɛnti", "num")), "cats": entry(("kˈæts", "noun")), "gone": entry(("ɡˈɒn", "verb")),
    "bass": entry(("bˈeɪs", "noun"), ("bˈæs", "noun")), "said": entry(("sˈɛd", "verb")),
}


@pytest.mark.parametrize(("source", "british", "wanted"), [
    ("/ˈwɔː.tə(ɹ)/", True, "wˈɔːtə"),
    ("/ˈtiːt͡ʃə/", True, "tˈiːʧə"),
    ("/ˈkɑɹ/", False, "kˈɑː"),
    ("/ˈlɑt/", False, None),  # the American LOT vowel does not give the British one
    ("/əˈbaʊt/", True, "əbˈaʊt"),
    ("/-ɪŋ/", True, None),
    ("/dɪˈkəʊdɪŋ(ɡ)/", True, "dɪkˈəʊdɪŋ"), ("/ˈbeɪˌðɪŋ(ɡ)/", True, "bˈeɪðɪŋ"), ("/ˈtɹaɪflɪŋ/", True, "tɹˈaɪflɪŋ"),
])
def test_dictionary_ipa_gets_one_form(source, british, wanted):
    assert normalize_ipa(source, british) == wanted


def test_the_vowel_of_the_follows_the_next_word():
    assert label("The cat sat.", DICTIONARY).ipa == "ðə kˈæt sˈæt."
    assert label("The apple.", DICTIONARY).ipa == "ði ˈæpəl."


def test_a_hyphen_between_two_spoken_words_stays():
    dictionary = {**DICTIONARY, "Wi-Fi": entry(("wˈaɪfaɪ", "noun"))}
    assert label("The cat-to-apple Wi-Fi sat.", dictionary).ipa == "ðə kˈæt-tu-ˈæpəl wˈaɪfaɪ sˈæt."
    assert label("Cat- and cats sat - twenty.", dictionary).ipa == "kˈæt ənd kˈæts sˈæt twˈɛnti."


def test_a_sentence_with_an_uncertain_word_has_no_label():
    for text, kind in (("The bass sat.", "reading"), ("The zorp sat.", "word"), ("The / cats.", "spoken")):
        found = label(text, DICTIONARY)
        assert found.ipa is None
        assert [reason[0] for reason in found.reasons] == [kind]


@pytest.mark.parametrize(("text", "wanted"), [
    ("A cat sat.", "ə kˈæt sˈæt."), ("The cat sat. A cat sat.", "ðə kˈæt sˈæt. ə kˈæt sˈæt."),
    ("Cat A sat.", "kˈæt ˈeɪ sˈæt."), ("Cat A", "kˈæt ˈeɪ"), ("The cat, A, sat.", "ðə kˈæt, ˈeɪ, sˈæt."),
    ("A and cat A sat.", "ˈeɪ ənd kˈæt ˈeɪ sˈæt."), ("A is twenty.", "ˈeɪ ɪz twˈɛnti."), ("The A-cat sat.", "ði ˈeɪ-kˈæt sˈæt."),
    ('The "A" sat.', 'ði "ˈeɪ" sˈæt.'),
    ("The A Cat sat.", None), ("Cat — A cat sat.", None), ("Cat-A-cat sat.", None), ("The cat said A cat sat.", None),
    ("G A M", "ʤˌiːˌeɪˈɛm"), ("A P I.", "ˌeɪpˌiːˈaɪ."), ("The A P I sat.", "ði ˌeɪpˌiːˈaɪ sˈæt."), ("A P I cats sat.", None), ("C P A cats sat.", "sˌiːpˌiːˈeɪ kˈæts sˈæt."),
])
def test_a_capital_a_is_the_letter_the_article_or_not_certain(text, wanted):
    found = label(text, DICTIONARY)
    assert found.ipa == wanted
    assert wanted or [kind for kind, *_ in found.reasons] == ["letter"]


def test_made_letters_are_read_by_name_and_half_have_a_full_stop():
    rows = letter_rows("ABCDEFGHIJKLMNOPQRSTUVWXYZ", {"A", "I"}, spell, lambda text: text != "A B", random.Random(1))
    assert len({row["text"].strip(".") for row in rows}) == len(rows) and "A B" not in {row["text"].strip(".") for row in rows}
    assert abs(sum(row["text"][-1] == "." for row in rows) - len(rows) / 2) < 1
    assert all(row["ipa"] == label(row["text"], DICTIONARY).ipa for row in rows)


def test_each_letter_frame_has_a_label_for_a_and_i():
    lines = (ROOT / "texts" / "g2p" / "frames_en.tsv").read_text(encoding="utf-8").splitlines()
    frames = [line for line in lines if line[0] != "#" and "{letter}" in line]
    known = DICTIONARY | {w.lower(): entry(("kˈæt", "noun")) for frame in frames for w in re.findall(r"[A-Za-z]+", frame.replace("{letter}", "").replace("{place}", " ".join(PLACES)))}
    found = Counter()
    assert not any(re.search(r"\b[AI]\b", frame) for frame in frames)
    for row in fill([(frame, "", "") for frame in frames for _ in range(30)], Values(["cat"], known), random.Random(1)):
        sounds = dict(zip(re.findall(r"[\w']+", row["text"]), re.findall(r"[^\s.,?-]+", row["ipa"]), strict=True))
        for letter in {"A", "I"} & sounds.keys():
            found[letter] += 1
            assert sounds[letter] == {"A": "ˈeɪ", "I": "ˈaɪ"}[letter]
    assert min(found["A"], found["I"]) > 100


def test_a_row_with_a_new_label_is_marked(tmp_path):
    (tmp_path / "train.jsonl").write_text('{"text": "Cat A", "ipa": "kˈæt ə"}\n{"text": "cat", "ipa": "kˈæt"}\n', encoding="utf-8")
    rows = [{"text": text, "ipa": ipa, "source": "x"} for text, ipa in (("Cat A", "kˈæt ˈeɪ"), ("cat", "kˈæt"), ("A P I", "ˌeɪpˌiːˈaɪ"))]
    assert mark_corrected(rows, tmp_path / "train.jsonl") == 1
    assert [row["source"] for row in rows] == ["corrected", "x", "x"]


def test_a_set_for_a_short_training_keeps_the_characters(tmp_path):
    (tmp_path / "manifest.json").write_text('{"characters": "abπ"}', encoding="utf-8")
    rows = [{"text": "abc"}] * 20 + [{"text": "x"}]
    assert alphabet(rows, tmp_path / "train.jsonl") == set("abπ")
    assert alphabet(rows, None) == set("abc")


@pytest.mark.parametrize(("text", "verb"), [
    ("Update the cat.", True), ("Please update cat.", True), ("The cat, update it.", True), ("The latest update sat.", False), ("The update sat.", False),
    ("Security updates sat.", False), ("The cat updates the cat.", True), ("Checks for updates.", False), ("Update.", None)])
def test_the_words_next_to_update_say_if_it_is_a_verb(text, verb):
    dictionary = {w: {"readings": [{"ipa": "kˈæt", "pos": ["noun"], "gloss": ""}], "sure": True} for w in ("cat", "please", "it", "latest", "sat", "security", "checks")}
    dictionary |= {w: {"readings": [{"ipa": i, "pos": [p], "gloss": ""} for i, p in (("ˈʌpdˌeɪt" + s, "noun"), ("ʌpdˈeɪt" + s, "verb"))], "sure": True} for w, s in (("update", ""), ("updates", "s"))}
    found = label(text, dictionary)
    assert ("ʌpdˈeɪt" in found.ipa if found.ipa else None) == verb


def test_the_forms_of_a_corrected_word_have_its_sounds():
    old = {"samples": entry(("sˈæmpəlz", "noun")), "sampled": entry(("sˈæmpəld", "verb")), "sampler": entry(("sˈæmplə", "noun"))}
    new = _forms("sample", entry(("sˈɑːmpəl", "noun", "verb"))["readings"], old)
    assert {w: [r["ipa"] for r in rs] for w, rs in new.items()} == {"samples": ["sˈɑːmpəlz"], "sampled": ["sˈɑːmpəld"]}


def test_an_answer_completes_the_label():
    found = label("The bass sat.", DICTIONARY)
    place = found.reasons[0][1]
    assert found.settle({place: "bˈeɪs"}).ipa == "ðə bˈeɪs sˈæt."


def test_the_forms_of_a_word_are_in_one_family():
    assert len({family(w) for w in ("walk", "walks", "walked", "walking", "walker")}) == 1


def test_every_hard_sentence_has_a_reviewed_form():
    for line in (ROOT / "texts" / "g2p" / "hard_en.tsv").read_text(encoding="utf-8").splitlines():
        if not line.startswith("#"):
            text, _, support = line.split("\t")
            assert text and support


def test_hard_cases_need_an_answer_for_each_uncertain_word(tmp_path):
    path = tmp_path / "hard.tsv"
    path.write_text("The bass sat.\tbass=bˈeɪs\ta source\n", encoding="utf-8")
    assert hard_cases(path, DICTIONARY)[0]["ipa"] == "ðə bˈeɪs sˈæt."
    path.write_text("The bass sat.\t\ta source\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no answer"):
        hard_cases(path, DICTIONARY)


def test_edit_distance():
    assert evaluate.edits("kitten", "sitting") == 3
    assert evaluate.edits("", "abc") == 3
    assert evaluate.edits("abc", "") == 3
    assert evaluate.edits(["a", "b", "c", "d"], ["d"]) == 3


SMALL = Config(characters="abcdefghijklmnopqrstuvwxyzT .", symbols=SYMBOLS, channels=32, feedforward=64, layers=1,
               heads=2)


def test_padding_and_the_model_file_do_not_change_the_output(tmp_path):
    torch.manual_seed(0)
    model = G2P(SMALL).eval()
    texts = ["The cat sat.", "a", "zebra zebra zebra zebra"]
    codec = Codec(SMALL)
    one_by_one = [phonemes(model, codec, text).ipa for text in texts]
    assert evaluate.outputs(model, texts) == one_by_one
    save_model(model.half().float(), tmp_path / "g2p.safetensors")
    assert load_model(tmp_path / "g2p.safetensors").config == SMALL


LIST = {"cat": ["kˈæt", "kˈɑːt"], "read": ["ɹˈiːd", "ɹˈɛd"]}


def test_the_chance_of_a_word_is_the_loss_of_torch():
    generator = np.random.default_rng(0)
    for symbols in ([3], [1, 2, 3], [4, 4, 1], [2, 2, 2]):
        scores = torch.from_numpy(generator.normal(size=(7, 6))).log_softmax(-1)
        loss = torch.nn.functional.ctc_loss(scores[:, None], torch.tensor([symbols]), torch.tensor([7]),
                                            torch.tensor([len(symbols)]), reduction="sum")
        assert chance(scores.numpy(), np.array(symbols)) == pytest.approx(-loss.item())


def test_a_listed_word_has_a_listed_pronunciation_and_the_model_file_keeps_the_list(tmp_path):
    for seed in range(20):  # the weights are random, so the output is bad everywhere else
        torch.manual_seed(seed)
        model = G2P(SMALL).eval()
        model.readings = LIST
        save_model(model, tmp_path / "g2p.safetensors")
        model = load_model(tmp_path / "g2p.safetensors")
        assert model.readings == LIST
        out = evaluate.outputs(model, ["The cat read.", "Cat's a read cat"])
        assert all(any(ipa in text for ipa in LIST[word]) for text in out for word in LIST)


def test_the_int8_file_has_each_weight_to_half_a_step_and_all_the_rest(tmp_path):
    model = G2P(SMALL).eval()
    model.readings = {"bass": ["bˈæs", "bˈeɪs"]}
    model.known = Known.of({"cat", "sat"})
    save_model(model, tmp_path / "g2p.safetensors")
    files = set()
    for _ in range(8):
        int8.main([str(tmp_path / "g2p.safetensors"), str(tmp_path / "int8.safetensors")])
        files.add((tmp_path / "int8.safetensors").read_bytes())
    assert len(files) == 1
    before, after = load_model(tmp_path / "g2p.safetensors"), load_model(tmp_path / "int8.safetensors")
    assert after.config == before.config and after.readings == before.readings
    assert (after.known.table == before.known.table).all()
    for name, old in before.state_dict().items():
        new = after.state_dict()[name]
        if old.dim() < 2:
            assert torch.equal(new, old)
            continue
        others = tuple(range(old.dim() - 1)) if int8.is_table(name) else tuple(range(1, old.dim()))
        step = old.abs().amax(others, keepdim=True) / 127
        assert ((new - old).abs() <= step * 0.51).all(), name


def scores_of(text: str, words: list[str], doubt: float) -> tuple[np.ndarray, np.ndarray]:
    """The scores of a model that gives `words`, each in the slots of its word, and `doubt` for all else."""
    codec, counts = Codec(SMALL), np.array([slots(c) for c in text])
    scores = np.full((counts.sum(), len(SYMBOLS) + 1), doubt)
    starts = np.cumsum(counts) - counts
    place = 0
    for word, source in zip(words, text.split(" "), strict=True):
        ids = codec.encode_symbols(word)
        at = starts[place] + np.arange(sum(slots(c) for c in source))
        scores[at, 0] = 1.0
        scores[at[: len(ids)], 0], scores[at[: len(ids)], ids] = doubt, 1.0
        place += len(source) + 1
        if place < len(text):
            scores[starts[place - 1], codec.symbol_table[" "]] = 1.0
            scores[starts[place - 1] + 1 : starts[place], 0] = 1.0
    return torch.from_numpy(scores).log_softmax(-1).numpy(), counts


def test_the_list_mends_a_mix_and_changes_no_other_word():
    codec = Codec(SMALL)
    for mix, wanted in (("ɹˈiɛd", {"ɹˈiːd", "ɹˈɛd"}), ("ɹˈiːd", {"ɹˈiːd"}), ("ɹˈɛd", {"ɹˈɛd"})):
        scores, counts = scores_of("zebra read.", ["zˈɛb", f"{mix}."], -9.0)
        assert choose("zebra read.", scores, counts, codec, {}, KNOWN).ipa == f"zˈɛb {mix}."
        found = choose("zebra read.", scores, counts, codec, LIST, KNOWN)
        first, second = found.ipa.split(" ")
        assert found.words[1].ipa == second[:-1]
        assert first == "zˈɛb"
        assert second[:-1] in wanted
        assert second[-1] == "."


KNOWN = Known.of(["read", "cat"])


def test_each_word_has_its_place_its_phonemes_and_its_doubt():
    codec = Codec(SMALL)
    text = "The zebra read."
    scores, counts = scores_of(text, ["ðə", "zˈɛb", "ɹˈɛd."], -9.0)
    words = choose(text, scores, counts, codec, {}, Known.of(["the", "read"])).words
    assert words == [("The", 0, "ðə", None), ("zebra", 4, "zˈɛb", "new"), ("read", 10, "ɹˈɛd", None)]
    scores, counts = scores_of(text, ["ðə", "zˈɛb", "ɹˈɛd."], 0.9)  # each slot likes its symbol only a little more
    assert [w.doubt for w in choose(text, scores, counts, codec, {}, Known.of(["the", "zebra"])).words] == ["unsure", "unsure", "new"]


def test_the_filter_knows_each_word_of_the_training_and_few_others(tmp_path):
    words = [f"word{chr(97 + n % 26)}{n}" for n in range(20_000)]
    known = Known.of(words)
    assert all(word in known and f"{word}'s" in known and word.capitalize() in known for word in words)
    assert sum(f"other{n}" in known for n in range(20_000)) < 400
    assert "ZEBRA" not in Known.of(["zebra"])
    model = G2P(SMALL)
    model.known = known
    save_model(model, tmp_path / "g2p.safetensors")
    assert (load_model(tmp_path / "g2p.safetensors").known.table == known.table).all()


def test_a_listed_word_is_found_in_its_other_forms():
    assert find("Read", LIST) == LIST["read"]
    assert find("cat's", LIST) == ["kˈæts", "kˈɑːts"]
    assert find("CAT", LIST) == find("cats", LIST) == []


def test_ctc_slots():
    assert fits("cat", "kˈæt")
    assert not fits("c", "kˈæt")


def write_set(folder: Path) -> None:
    folder.mkdir()
    rows = [("cat", "kˈæt"), ("cats", "kˈæts"), ("apple", "ˈæpəl"), ("The cat sat.", "ðə kˈæt sˈæt.")]
    lines = [json.dumps({"text": t, "ipa": i, "source": "word"}) for t, i in rows]
    for name in ("train", "words", "sentences"):
        (folder / f"{name}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (folder / "manifest.json").write_text(json.dumps(
        {"characters": SMALL.characters, "symbols": SYMBOLS, "files": {"train": "x"}}), encoding="utf-8")


def command(data: Path, out: Path, steps: int) -> list[str]:
    return ["--data", str(data), "--out", str(out), "--steps", str(steps), "--device", "cpu", "--channels", "32",
            "--layers", "1", "--batch-slots", "60", "--log-every", "1", "--evaluate-every", "1000", "--warmup", "1"]


def test_a_stopped_run_ends_with_the_weights_of_a_run_with_no_stop(tmp_path):
    write_set(tmp_path / "set")
    train.main(command(tmp_path / "set", tmp_path / "whole", 12))
    train.main(command(tmp_path / "set", tmp_path / "parts", 5))
    train.main(command(tmp_path / "set", tmp_path / "parts", 12))
    whole, parts = (torch.load(tmp_path / name / "checkpoint-00000012.pt", weights_only=True) for name in ("whole", "parts"))
    assert all(torch.equal(whole["model"][k], parts["model"][k]) for k in whole["model"])


def test_a_run_can_start_from_the_weights_of_another_run(tmp_path):
    write_set(tmp_path / "set")
    train.main(command(tmp_path / "set", tmp_path / "first", 3))
    first = tmp_path / "first" / "checkpoint-00000003.pt"
    train.main([*command(tmp_path / "set", tmp_path / "second", 1), "--start", str(first), "--learning-rate", "0"])
    before, after = (torch.load(path, weights_only=True) for path in (first, tmp_path / "second" / "checkpoint-00000001.pt"))
    assert after["step"] == 1
    assert all(torch.equal(before["model"][k], after["model"][k]) for k in before["model"])


def test_a_model_with_no_hyphen_learns_it_from_the_space(tmp_path):
    write_set(tmp_path / "set")
    manifest = tmp_path / "set" / "manifest.json"
    new = manifest.read_text()
    manifest.write_text(json.dumps({**json.loads(new), "symbols": SYMBOLS[:-1]}))
    train.main(command(tmp_path / "set", tmp_path / "first", 3))
    manifest.write_text(new)
    train.main([*command(tmp_path / "set", tmp_path / "second", 1), "--start", str(tmp_path / "first" / "checkpoint-00000003.pt"), "--learning-rate", "0"])
    before, after = (load_model(tmp_path / name / "g2p.safetensors") for name in ("first", "second"))
    codes = torch.from_numpy(Codec(SMALL).encode("the cat sat").astype(np.int64))[None]
    old, grown = before(codes)[0], after(codes)[0]
    assert torch.equal(grown[..., :-1], old)
    assert torch.allclose(grown[..., -1], old[..., 1 + SYMBOLS.index(" ")] - train.LOWER, atol=1e-2)


def test_a_corrected_row_comes_more_often(tmp_path):
    rows = [{"text": "cat", "ipa": "kˈæt", "source": source} for source in ("corrected", "sentence")]
    batches = train.Rows(rows, SMALL, torch.device("cpu"), {"corrected": 4}).epoch(0, 0, 60)
    assert sorted(n for batch in batches for n in batch) == [0, 0, 0, 0, 1]


def test_sigterm_saves(tmp_path):
    write_set(tmp_path / "set")
    process = subprocess.Popen([sys.executable, "-m", "aula_voice.g2p.train",
                                *command(tmp_path / "set", tmp_path / "run", 10**9)], stdout=subprocess.PIPE, text=True)
    for line in process.stdout:
        if json.loads(line).get("step", 0) >= 3:
            process.send_signal(signal.SIGTERM)
            break
    rest = process.stdout.read().splitlines()
    assert process.wait() == 1
    stopped = json.loads(rest[-1])
    assert stopped["event"] == "stop"
    assert (tmp_path / "run" / f"checkpoint-{stopped['step']:08d}.pt").exists()


def test_other_data_does_not_continue_a_run(tmp_path):
    write_set(tmp_path / "set")
    train.main(command(tmp_path / "set", tmp_path / "run", 2))
    manifest = tmp_path / "set" / "manifest.json"
    manifest.write_text(manifest.read_text().replace('"x"', '"y"'))
    with pytest.raises(SystemExit, match="data"):
        train.main(command(tmp_path / "set", tmp_path / "run", 4))


def test_the_accuracy_of_a_heteronym_is_its_place_only():
    rows = [{"ipa": "ðə bˈæs swˈæm.", "heteronyms": [["bass", "bˈæs", 1, ["bˈæs", "bˈeɪs"]]]}] * 2
    assert evaluate.heteronyms(rows, ["ðə bˈæs swˈʌm.", "ðə bˈeɪs swˈæm."]) == {"bass bˈæs": (1, 2)}
    assert evaluate.mixes(rows, ["ðə bˈeɪs swˈæm.", "ðə bˈæɪs swˈæm."], Shape(SYMBOLS)) == 1


@pytest.mark.parametrize(("text", "wanted"), [
    ("Install node dot json.", "ɪnstˈɔːl nˈəʊd dˈɒt ʤˈeɪsən."), ("Install node dot J S.", "ɪnstˈɔːl nˈəʊd dˈɒt ʤˌeɪˈɛs."),
    ("Install node.js.", None), ("Install node.", "ɪnstˈɔːl nˈəʊd."),
    ("The U.S.", "ðə jˈuː ˈɛs."),
    ("Node: no. Two sat.", "nˈəʊd: nˈəʊ. tˈuː sˈæt."),
])
def test_the_end_of_a_file_name_and_the_points_of_a_short_form(text, wanted):
    known = {"install": entry(("ɪnstˈɔːl", "verb")), "node": entry(("nˈəʊd", "noun")), "demo": entry(("dˈɛməʊ", "noun")),
             ".json": entry(("ʤˈeɪsən", "")), "dot": entry(("dˈɒt", "noun")), "no": entry(("nˈəʊ", "")), "two": entry(("tˈuː", "num")), "sat": entry(("sˈæt", "verb"))}
    assert label(text, known).ipa == wanted


def test_a_frame_gives_the_article_and_the_phonemes_of_its_value():
    known = DICTIONARY | {"costs": entry(("kˈɒsts", "verb"))}
    values = Values(["cat"], known)
    rows = fill([("A/an {letters} sat.", "", "")] * 50, values, random.Random(1))
    assert len(rows) > 25  # "A T": the first letter can be a word or a part of the name
    for row in rows:
        article, letters, *_ = row["text"].split()
        assert (article == "An") == (letters[0].upper() in "AEFHILMNORSX")
        assert row["ipa"].startswith("ən " if article == "An" else "ə ")


def test_a_held_out_sentence_keeps_its_label_but_for_a_corrected_word():
    known = DICTIONARY | {"data": entry(("dˈeɪtə", "noun")) | {"hand": True}}
    row = {"text": "The bass data sat.", "ipa": "ðə bˈæs dˈɑːtə sˈæt.", "heteronyms": [["bass", "bˈæs", 1]]}
    new = correct(row, known)
    assert new["ipa"] == "ðə bˈæs dˈeɪtə sˈæt."
    assert new["heteronyms"] == [["bass", "bˈæs", 1, ["bˈeɪs", "bˈæs"]]]


def test_a_whole_vowel_is_one_symbol():
    codec = Codec(SMALL)
    ipa = "ðə bˈəʊt, ənd ˌɛnʤˈiː kˈɑːm."
    ids = codec.encode_symbols(ipa)
    assert len(ids) < len(ipa) and codec.decode(ids) == ipa


def test_a_word_has_one_main_stress():
    assert one_main_stress("ˌɪntjˈuːˈɪtɪv kˈæt—dˈɒɡ") == "ˌɪntjˌuːˈɪtɪv kˈæt—dˈɒɡ"


def test_a_word_in_capitals_has_the_phonemes_of_its_sentence():
    rows = [{"text": "The cat gave us tea.", "ipa": "ðə kˈæt ɡˈeɪv əs tˈiː.", "source": "tatoeba"}] * 40
    out = capitals(rows, {"TEA": {}}, {"the", "cat", "gave", "us", "tea"}, 40, random.Random(1))
    assert {row["ipa"] for row in out} == {rows[0]["ipa"]}
    assert {word for row in out for word in row["text"].strip(".").split() if word.isupper()} == {"THE", "CAT", "GAVE"}


def test_each_frame_of_a_reading_has_its_word():
    for word, reading, frame in readings_frames():
        assert re.search(rf"\b{word}\b", frame, re.I) and right_shape(reading)
    row = fill([("The cats read.", "read", "ɹˈɛd")], Values(["cat"], DICTIONARY), random.Random(1))[0]
    assert row["ipa"].endswith("ɹˈɛd.")
