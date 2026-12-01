"""The front end gives the same phonemes as aula's (the snapshots of aula's
`packages/aula-narration/src/phonemize.test.ts`)."""

from aula_voice.text import phonemize, read_numbers


def test_british_phonemes_keep_punctuation_and_stress():
    assert phonemize("A bank lends the deposits of savers to borrowers, plus interest.") == (
        "ɐ bˈaŋk lˈɛndz ðə dɪpˈɒzɪts ɒv sˈeɪvəz tə bˈɒɹəʊəz, plˈʌs ˈɪntɹɛst."
    )
    assert phonemize("In 2023, it covered $250,000 per depositor!") == (
        "ɪn tˈuː θˈaʊzənd ən twˈɛnti θɹˈiː, ɪt kˈʌvəd tˈuːhˈʌndɹɪdən fˈɪfti θˈaʊzənd dˈɒləz pɜː dɪpˈɒzɪtə!"
    )


def test_numbers_are_read_whole():
    cases = {
        "$1": "wˈɒn dˈɒlə",
        "$1.5 million": "wˈɒn pɔɪnt fˈaɪv mˈɪliən dˈɒləz",
        "$250,000": "tˈuːhˈʌndɹɪdən fˈɪfti θˈaʊzənd dˈɒləz",
        "1, 2, 3": "wˈɒn, tˈuː, θɹˈiː",
        "1,500": "wˈɒn θˈaʊzənd fˈaɪvhˈʌndɹɪd",
        "10%": "tˈɛn pəsˈɛnt",
        "3,000.50": "θɹˈiː θˈaʊzənd pɔɪnt fˈaɪv zˈiəɹəʊ",
        "€40,000": "fˈɔːti θˈaʊzənd jˈʊəɹəʊz",
    }
    assert {text: phonemize(text) for text in cases} == cases
    assert read_numbers("$1.5 million") == "1.5 million dollars"
