"""The rules of the Portuguese and Spanish G2P: the sounds, the lists, the labels and the doubts."""

import importlib.util
import random
import re
from pathlib import Path

import pytest

from aula_voice.g2p.choice import WORD, Known, Shape
from aula_voice.g2p.front import inputs
from aula_voice.g2p.romance import lists, portuguese, spanish
from aula_voice.g2p.romance.data import symbols
from aula_voice.g2p.romance.frames import SLOTS, Values, fill
from aula_voice.g2p.romance.sentences import Language, accented, label, rows

ROOT = Path(__file__).resolve().parents[1]
MODULES = (portuguese, spanish)
both = pytest.mark.parametrize("module", MODULES, ids=lambda module: module.CODE)


def language(module, more: str = "") -> Language:
    """The word lists, the words of the numbers and of the short forms, and `more` words from their spelling: "casa:f livro"."""
    words = dict(lists.words(module))
    texts = [*map(str, (*range(130), *range(200, 1001, 100), 2 * 10**6)), *(f"{n}{sign}" for n in range(1, 101) for sign in "ºª"), "-1 °C 3 GB 2 MB 5 KB 7 TB 9% 4 dB",
             "5 min 6 ms 7 s 8 h 60 kHz 6 MHz 7 GHz 8 Hz", *(f"{sign} 2,50" for sign in module.MONEY), "R$ 1,01", "10 kbps 5 Mbps", "v2.4 01/02/2020 3,5", "2/3 3/4 2/5"]
    said = " ".join([*(text for found in inputs(texts, module.CODE) for text in found), *module.MONTHS, *module.SHORT.values(), "de y e"])
    for item in [*(w for w in WORD.findall(said) if w not in words and module.read(w)), *more.split()]:
        word, _, gender = item.partition(":")
        words[word] = {"word": word, "readings": [{"ipa": module.read(word)[0], "pos": ["noun"], "gloss": ""}], "sure": True, "gender": gender}
    return Language(module, words)


@pytest.mark.parametrize(("word", "wanted"), [
    ("tia", "ʧˈiɐ"), ("cidade", "sidˈaʤɪ"), ("casa", "kˈazɐ"), ("carro", "kˈaxʊ"), ("porta", "pˈɔrtɐ"), ("Brasil", "bɾazˈiw"), ("mão", "mˈɐ̃w̃"),
    ("campo", "kˈɐ̃pʊ"), ("ninho", "nˈiɲʊ"), ("coração", "koɾasˈɐ̃w̃"), ("também", "tɐ̃bˈẽj̃"), ("queijo", "kˈejʒʊ"), ("exame", "ezˈɐ̃mɪ"), ("tcheco", "ʧˈɛkʊ"), ("triunfo", "tɾiˈũfʊ")])
def test_portuguese_spelling_gives_the_sounds(word, wanted):
    options = portuguese.read(word)
    assert portuguese._nfd(wanted) in options, options


@pytest.mark.parametrize(("word", "wanted"), [
    ("cielo", "sjˈelo"), ("zapato", "sapˈato"), ("guitarra", "ɡitˈara"), ("pingüino", "pinɡwˈino"), ("calle", "kˈaʝe"), ("huevo", "wˈebo"), ("hierba", "ʝˈeɾba"),
    ("país", "paˈis"), ("canción", "kansjˈon"), ("niño", "nˈiɲo"), ("deshacer", "desasˈeɾ"), ("reloj", "relˈox"), ("ciudad", "sjudˈad"), ("muy", "mˈuj")])
def test_spanish_spelling_gives_the_sounds(word, wanted):
    assert spanish.read(word) == [wanted]


@both
def test_each_word_of_the_lists_can_be_said(module):
    shape = Shape(symbols(module))
    for word, entry in lists.words(module).items():
        for reading in entry["readings"]:
            assert shape.right(reading["ipa"]) and reading["ipa"].count("ˈ") == 1, (word, reading["ipa"])


@both
def test_the_shape_refuses_a_broken_word(module):
    shape = Shape(symbols(module))
    word = next(iter(module.read("banana")))
    assert shape.right(word)
    for broken in (re.sub("ˈ\\w̃?", "ˈ", word) + "n", word + "ˈ", word + word, "ˈ", "bɡ", ""):
        assert not shape.right(broken), broken


@pytest.mark.parametrize(("module", "text", "wanted"), [
    (portuguese, "A Srta. Silva.", "A senhorita Silva."), (portuguese, "A fig. cinco.", "A figura cinco."), (portuguese, "O jogo ponto py.", "O jogo ponto P Y."),
    (portuguese, "O jogo, Jr.", "O jogo, júnior."), (spanish, "La Srta. Silva.", "La señorita Silva."), (spanish, "Ley núm. cinco.", "Ley número cinco."),
    (spanish, "Ley: no. Cinco.", "Ley: no. Cinco."), (spanish, "Casa punto py.", "Casa punto P Y.")])
def test_a_short_form_and_the_end_of_a_file_name_sound_as_their_words(module, text, wanted):
    known = language(module, "o a el jogo:m Silva ley:f figura:f casa:f no")
    known.words["jogo"]["readings"] = known.words["jogo"]["readings"][:1]
    assert label(text, known).ipa == label(wanted, known).ipa is not None


@both
def test_a_point_inside_a_name_is_not_certain(module):
    assert label("Casa.js", language(module, "casa:f")).ipa is None


@pytest.mark.parametrize(("text", "wanted"), [
    ("Que, sim.", "kɪ, sˈĩ."), ("Que: sim.", "kɪ: sˈĩ."), ("O quê?", "ʊ kˈe?"), ("Por que, sim.", "por kˈe, sˈĩ."), ("Ela se case.", "ˌelɐ sɪ kˈazɪ."),
    ("O case.", "ʊ kˈejzɪ."), ("Nice é sim.", "nˈisɪ ɛ sˈĩ."), ("O nice.", "ʊ nˈajsɪ."),
    ("Ela me gelo.", "ˌelɐ mɪ ʒˈɛlʊ."), ("Sim-me gelo.", None)])
def test_the_words_near_a_portuguese_word_give_its_sound(text, wanted):
    assert label(text, language(portuguese, "sim quê")).ipa == (wanted and portuguese._nfd(wanted))


@pytest.mark.parametrize(("text", "wanted"), [("Lee la casa.", "lˈee la kˈasa."), ("La casa de Lee.", "la kˈasa de lˈi."), ("Miles Davis.", "mˈajls dˈabis."), ("Miles de casa.", "mˈiles de kˈasa.")])
def test_a_name_is_not_the_spanish_word_with_its_letters(text, wanted):
    assert label(text, language(spanish, "lee miles casa Davis")).ipa == wanted


def test_a_plural_has_the_sounds_of_its_singular():
    more = {module: lists.plurals(lists.words(module), module) for module in MODULES}
    assert [more[portuguese][w]["readings"][0]["ipa"] for w in ("caches", "logins", "firewalls")] == [portuguese._nfd(i) for i in ("kˈɛʃɪs", "lˈɔɡĩs", "fˌajerwˈɔws")]
    assert more[spanish]["logins"]["readings"][0]["ipa"] == "lˈoɡins" and "compostos" not in more[portuguese]


def test_a_row_with_digits_gets_the_words_of_aula_and_keeps_its_answers():
    known = language(portuguese, "casas:f amigas:f")
    same = {"text": "As casas.", "ipa": "as kˈazɐs.", "source": "x"}
    old = {"text": "Jogo 3 casas.", "ipa": "ʒˈɔɡʊ tɾˈes kˈazɐs.", "source": "x"}
    out, counts = rows(known).through([same, old, {**old, "text": "Jogo 5 casas.", "ipa": "ʒˈɔɡʊ sˈĩkʊ kˈazɐs."}])
    assert out == [same, {**old, "text": "Jogo três casas.", "ipa": portuguese._nfd("ʒˈɔɡʊ tɾˈes kˈazɐs.")}]
    assert counts["changed"] == 2 and counts["out: the same but for its numbers, or a repeat"] == 1


@both
def test_a_frame_has_a_label_for_each_slot(module):
    known, rng = language(module, "casa:f tarde:f"), random.Random(2)
    known.words["casa"]["readings"][0]["pos"] = ["noun"]
    known.words["casas"] = {**known.words["casa"], "word": "casas"}
    known.genders["casas"] = "f"
    values = Values(["casa", "tarde"], known)
    name = "casa"
    for slot in sorted({*SLOTS, "nth", "things"}):
        good = fill([f"{name.capitalize()} {{{slot}}} {name}."] * 30, values, rng)
        assert len(good) > 15, slot
        assert all("{" not in row["text"] and Shape(symbols(module)).right(row["ipa"]) for row in good)


@pytest.mark.parametrize(("text", "wanted"), [("O jogo acabou.", "ʒˈoɡʊ"), ("Eu jogo.", "ʒˈɔɡʊ"), ("Jogo.", None), ("Uma colher.", "koʎˈɛr"), ("Depois os solto.", "sˈɔwtʊ")])
def test_the_word_before_decides_a_heteronym_or_nothing_does(text, wanted):
    found = label(text, language(portuguese, "acabou depois"))
    readings = [t.ipa for t in found.tokens if t.text.lower() in ("jogo", "colher", "solto")]
    assert readings == [wanted] if wanted else [kind for kind, *_ in found.reasons] == ["reading"]


@both
def test_letters_with_spaces_are_letters_where_that_is_certain(module):
    known = language(module, "casa:f casas:f")
    spelled = lists.spell("API", module)
    assert label("A P I", known).ipa == spelled and label("A P I.", known).ipa == spelled + "."
    assert label("Casa A P I casa.", known).ipa.split()[1] == spelled
    assert [kind for kind, *_ in label("A P I casa.", known).reasons] == ["letter"]
    assert label("W A V E", known).ipa == lists.spell("WAVE", module)


def test_a_final_s_takes_the_voice_of_the_next_word_in_portuguese():
    known = language(portuguese, "casas amigas todas")
    assert label("As casas todas.", known).ipa == "as kˈazɐs tˈodɐs."
    assert label("As amigas.", known).ipa.startswith("az ")
    assert label("Casas, amigas.", known).ipa.startswith("kˈazɐs,")


@both
def test_the_filter_knows_the_words_with_accents(module):
    words = WORD.findall("Você já viu o avô? ÉPOCA, ação, índice, niño, pingüino, qué")
    known = Known.of(words)
    assert all(word in known for word in words) and "avó" not in known


def test_a_wrong_answer_gives_no_label_and_our_texts_are_never_asked():
    spec = importlib.util.spec_from_file_location("g2p_label_romance", ROOT / "scripts" / "g2p_label_romance.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    known = language(portuguese, "hoje")
    reasons = [["reading", 0, []]]
    asked = tool.questions([{"text": "Jogo hoje.", "source": source, "reasons": reasons} for source in ("tatoeba", tool.OWN)], known)
    assert [q["marked"] for q in asked] == ["[Jogo] hoje."] and asked[0]["source"] == "tatoeba"
    request = tool.reading_requests("reading", asked, known, random.Random(0))[0]
    assert {tool.chosen(request, asked[0], letter) for letter in "AB"} == {"ʒˈoɡʊ", "ʒˈɔɡʊ"}
    assert tool.chosen(request, asked[0], "X") is None and tool.chosen(request, asked[0], "C") is None


@pytest.mark.parametrize(("word", "wanted"), [
    ("calle", "kˈaʃe"), ("yo", "ʃˈo"), ("proyecto", "pɾoʃˈekto"), ("lluvia", "ʃˈubja"), ("inyectar", "inʃektˈaɾ"), ("hielo", "ʝˈelo"), ("hierba", "ʝˈeɾba"), ("rehierve", "reʝˈeɾbe"),
    ("hierbabuenilla", "ʝeɾbabwenˈiʃa"), ("rey", "rˈej"), ("ley", "lˈej")])
def test_the_letters_ll_and_y_are_the_sh_of_buenos_aires(word, wanted):
    known = language(spanish)
    known.words[word] = {"word": word, "readings": [{"ipa": spanish.read(word)[0], "pos": ["noun"], "gloss": ""}], "sure": True}
    assert label(f"La {word}.", known).ipa == f"la {wanted}."


def test_a_foreign_j_is_no_sh():
    known = language(spanish)
    assert [label(text, known).ipa for text in ("Java.", "YouTube.", "El JSON.", "J Y G")] == ["ʝˈaba.", "ʃutˈub.", "el ʝˈejson.", "xˌotaʃˌexˈe"]


def test_an_answer_with_the_sounds_of_the_word_list_gets_the_sh():
    known = language(spanish, "calle hielo yerba hierba")
    row = {"text": "Yerba, hierba y hielo: la calle Java-calle.", "ipa": "ʝˈeɾba, ʝˈeɾba i ʝˈelo: la kˈaʝe ʝˈaba kˈaʝe."}
    new = accented(row, known)
    assert new["ipa"] == "ʃˈeɾba, ʝˈeɾba i ʝˈelo: la kˈaʃe ʝˈaba kˈaʃe." and accented(new, known) == new
