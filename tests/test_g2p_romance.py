"""The rules of the Portuguese and Spanish G2P: the sounds, the lists, the numbers, the labels and the doubts."""

import importlib.util
import random
import re
from pathlib import Path

import pytest

from aula_voice.g2p.choice import WORD, Known, Shape
from aula_voice.g2p.romance import lists, numbers, portuguese, spanish
from aula_voice.g2p.romance.data import symbols
from aula_voice.g2p.romance.data import with_of
from aula_voice.g2p.romance.frames import RARER, SLOTS, Values, fill
from aula_voice.g2p.romance.sentences import Language, label

ROOT = Path(__file__).resolve().parents[1]
MODULES = (portuguese, spanish)
both = pytest.mark.parametrize("module", MODULES, ids=lambda module: module.CODE)


def language(module, more: str = "") -> Language:
    """The word lists, the words of the numbers, and `more` words from their spelling: "casa:f livro"."""
    words = dict(lists.words(module))
    said = " ".join([*(module.cardinal(n, gender) for n in [*range(130), *range(200, 1001, 100)] for gender in "mf"), *module.UNITS.values(), *module.SCALES, *module.MONTHS,
                     *module.TERMS.values(), *(numbers.ordinal(n, feminine, module) for n in [*range(1, 11), *range(20, 101, 10)] for feminine in (False, True)),
                     *(f"{name} {name}s" for name in module.PARTS.values()), module.HALF_WORD, *(word for names in module.MONEY.values() for word in names)])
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
    (portuguese, "São 21 casas.", "São vinte e uma casas."), (portuguese, "São 21 livros.", "São vinte e um livros."),
    (portuguese, "Mede 3,5 metros.", "Mede três vírgula cinco metros."), (portuguese, "São 1.024 livros.", "São mil e vinte e quatro livros."),
    (portuguese, "Custa R$ 2,50.", "Custa dois reais e cinquenta centavos."), (portuguese, "Subiu 5%.", "Subiu cinco por cento."),
    (portuguese, "O 1º livro e a 2ª casa.", "O primeiro livro e a segunda casa."), (portuguese, "São 2.000.000 livros.", "São dois milhões de livros."),
    (portuguese, "Faz -1 °C.", "Faz menos um grau Celsius."), (portuguese, "Li 2/5 do livro.", "Li dois quintos do livro."),
    (spanish, "Son 21 casas.", "Son veintiuna casas."), (spanish, "Son 21 libros.", "Son veintiún libros."),
    (spanish, "Mide 3,5 metros.", "Mide tres coma cinco metros."), (spanish, "Son 1.024 libros.", "Son mil veinticuatro libros."),
    (spanish, "Subió 5%.", "Subió cinco por ciento."), (spanish, "El 1º libro y la 1ª casa.", "El primer libro y la primera casa."),
    (spanish, "Hay 2.000.000 casas.", "Hay dos millones de casas."), (spanish, "Leí 2/5 del libro.", "Leí dos quintos del libro."),
])
def test_a_number_is_read_with_the_gender_of_its_noun(module, text, wanted):
    known = language(module, "casas:f livros:m libros:m casa:f livro:m libro:m metros:m")
    assert known.read(text) == wanted


@pytest.mark.parametrize(("text", "wanted"), [
    ("El puerto 443 es seguro.", "El puerto cuatrocientos cuarenta y tres es seguro."), ("Desde 2021 no hay casas.", "Desde dos mil veintiuno no hay casas."),
    ("El 500 casa.", "El quinientos casa."), ("Hay 500 casas.", "Hay quinientas casas."), ("La figura No. 5.", "La figura número cinco."),
    ("Decreto No.", "Decreto número."), ("Dijo que no.", "Dijo que no."), ("¿Vino? No.", "¿Vino? No.")])
def test_a_number_that_counts_nothing_has_no_gender_and_no_is_a_sign_or_a_word(text, wanted):
    assert language(spanish, "casas:f casa:f es:f no:m").read(text) == wanted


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


@both
def test_an_ordinal_and_a_fraction_in_words_come_back_from_their_digits(module):
    known, rng = language(module, "casa:f livro:m libro:m total:m"), random.Random(1)
    noun = "livro" if module is portuguese else "libro"
    for n in range(1, 101):
        for text in (f"{module.ARTICLES['f']} {numbers.ordinal(n, True, module)} casa.", known.read(f"{module.ARTICLES['m']} {n}º {noun}.")):
            digits = numbers.ordinals_in_digits(text, module, rng)
            assert re.search(rf"\b{n}[ºª]", digits) and known.read(digits) == text, (text, digits)


@both
def test_a_number_in_words_comes_back_from_its_digits(module):
    noun = "casas"
    known, rng = language(module, "casas:f"), random.Random(1)
    for n in range(1000):
        words = f"{module.cardinal(n, 'f')} {noun}."
        digits = numbers.in_digits(words, module, rng)
        if re.search(r"\d", digits):
            assert known.read(digits) == words, (words, digits)


@both
def test_a_round_number_of_millions_sounds_the_same_with_and_without_its_preposition(module):
    known, of = language(module, "casas:f"), module.TERMS["of"]
    made = {with_of(f"{n}.000.000 casas {n}.", known) for n in range(2, 10)}
    assert {f" {of} " in text for text in made} == {True, False}
    assert all(known.read(text).count(f" {of} ") == 1 for text in made)


@both
def test_a_frame_has_a_label_for_each_slot(module):
    known, rng = language(module, "casa:f tarde:f"), random.Random(2)
    known.words["casa"]["readings"][0]["pos"] = ["noun"]
    known.words["casas"] = {**known.words["casa"], "word": "casas"}
    known.genders["casas"] = "f"
    values = Values(["casa", "tarde"], known)
    name = "casa"
    for slot in sorted({*SLOTS, *RARER.values(), "nth", "things", "fraction"}):
        made = [fill(f"{name.capitalize()} {{{slot}}} {name}.", values, rng) for _ in range(30)]
        good = [row for row in made if row]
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
    assert label("W A V E", known).ipa == lists.spell("WAVE", module) and known.read("Casa W A V E") == "Casa W A V E"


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
