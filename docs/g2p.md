# The neural G2P

The G2P turns a sentence into the phonemes that a voice reads. It is one small model for each language. English (en-GB) is the only one now. The code is `src/aula_voice/g2p/`.

## Use

```bash
D=/home/lucas/fluff/aula-voice/data
.venv/bin/python -m aula_voice.g2p.words --data $D/g2p      # the word list
.venv/bin/python -m aula_voice.g2p.data --data $D/g2p --texts $D/texts/sources --aula /home/lucas/fluff/aula
bash scripts/g2p_train.sh                                   # train, or go on with a stopped run
.venv/bin/python -m aula_voice.g2p.evaluate <run>/g2p.safetensors $D/g2p/en-GB/hard.jsonl --show 40
```

The source files must be in `$D/g2p/sources/`. `words.py` has their addresses, their SHA-256 and their licenses. kaikki.org and Tatoeba replace their files, so the copy on disk is the pin.

## The model

- The input is the characters of a sentence. The output is one string of phonemes, spaces and punctuation.
- A transformer reads the characters. Then each character gives a few slots, and each slot gives one symbol or nothing (CTC). There is no loop over the output.
- The model file (`g2p.safetensors`, fp16) has the characters, the symbols and the sizes in its header.
- A new language is the same model and trainer with the data of that language. It needs its own rules in `symbols.py`, `words.py` and `sentences.py`.

## The phonemes

- One symbol is one character. `ʧ` and `ʤ` are one symbol. A diphthong is two (`eɪ`, `əʊ`, `aɪ`, `aʊ`, `ɔɪ`, `ɪə`, `ɛə`, `ʊə`).
- `ˈ` and `ˌ` are directly before the vowel, not before the syllable: `əbˈaʊt`.
- The accent has no r after a vowel (`kˈɑː`), and no linking r.
- Each word has its dictionary form. Only three things change with the sentence: a heteronym ("read"), a weak or strong form ("to", "that", "have"), and the vowel of "the" and "to" before a vowel.

The sources do not write the same sound in one way. `symbols.py` changes these:

| Rule | Example |
| --- | --- |
| Tie bars and two-letter affricates to one symbol | `t͡ʃ` → `ʧ` |
| The stress mark to the vowel | `ˈstɹiːt` → `stɹˈiːt` |
| A word with one syllable gets a stress mark | `kæt` → `kˈæt` |
| Syllabic consonants to `ə` and a consonant | `ˈbɒtl̩` → `bˈɒtəl` |
| Other letters for the same British vowel | `eə`, `ɛː` → `ɛə`; `əː` → `ɜː`; `oʊ` → `əʊ`; `a` → `æ` |
| r with no vowel after it is removed, and the vowel gets long | `kɑɹ` → `kˈɑː` |
| The weak end of "city" and "area" | `ɪ` → `i`; `ɪə` → `iə` |
| `tj`, `dj` in a weak syllable to `ʧ`, `ʤ` | "actual": `ˈæktjuəl` → `ˈækʧuəl` |
| Marks of fine detail (aspiration, dental and more) | removed |

An American transcription is used only when it gives the British vowel. The vowel of "lot" does not, so that entry is dropped.

## The data

| Part | Source | License |
| --- | --- | --- |
| Common words | Britfone | MIT |
| Other words, heteronyms, parts of speech | English Wiktionary (kaikki.org) | CC BY-SA 4.0 and GFDL |
| A check of the sounds, not in the data | WikiPron | CC BY-SA 4.0 and GFDL |
| Sentences | Tatoeba | CC BY 2.0 FR |
| Sentences | Common Voice 17 | CC0 |
| Sentences | LibriTTS-R | CC BY 4.0 |
| Sentences | `texts/` of this repository | ours |

- **A sentence label is made from the word list, and only when each word is certain.** If one word can have two sounds and the rules of `sentences.py` do not decide, the sentence goes to `unsure.jsonl`.
- `inflect.py` makes regular forms ("-s", "-ed", "-ing") of words in the dictionary.
- A number in digits has a label only when the words around it give one reading ("in 1984", "365 days", "5%"). `numbers.py` also puts other numbers of the same kind in these sentences.
- The split is by a hash. `words.jsonl` has words that no training row has in any form. `sentences.jsonl` has new sentences with known words. They are two different measures.
- `texts/g2p/hard_en.tsv` is the list of hard sentences, with the support of each label. `texts/g2p/hard_en_review.txt` has the ones that a person must decide.

## What it cannot learn yet

These have no certain label, so they are not in the training set:

- a stressed "that", "have", "do" or preposition, where the grammar does not decide
- a heteronym in a sentence where the words next to it do not decide
- times, dates, version numbers, telephone numbers, "$20 note"
- units and abbreviations ("8 GB", "e.g.")
- names that the dictionary does not have

`scripts/g2p_label.py` asks an LLM these small questions. It checks the answers with questions that have a certain answer. Its labels go in the training set at the next run of `aula_voice.g2p.data`.
