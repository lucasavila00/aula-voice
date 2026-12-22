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

- `aula.jsonl` has aula's narration where the label is certain. `texts/g2p/aula_en_review.tsv` has more of it, with a reason for each label. A person must check that file before a test uses it.

### The copies on R2

| What | On R2 | SHA-256 |
| --- | --- | --- |
| The data of run 43 (`en-GB/` and `dictionary.jsonl`), with each request to Claude and each answer | `r2:aula-voice/sets/g2p-en-43.tar.zst` | `99aaa3321bc2bdf6d54de3b3512bf32bba0d9072c72c5b4e5a0ad9cd762bb0eb` |
| The source files (`sources/`), and the Portuguese and Spanish data (`later-pt-es/`) | `r2:aula-voice/sets/g2p-sources.tar.zst` | `bb20f78c92c4d3398447d030d6a2ab2d998ed0f50fb864893b3dbb43a19d9861` |
| Run 42 at 40,000, trained without the labels from Claude | `r2:aula-voice/runs/42-g2p-en/milestone-00040000.pt` | `67d4b0e30c8276147441e0c4243a9314fa8a2d980cd81090365eb476cc362f20` |

Unpack the two sets into `$D/g2p/`. `aula.jsonl` comes from aula at commit `c42a8fdf6`: another commit gives another file.

## The labels from Claude

The rules do not decide each word: "read" can be now or in the past, and "that" can be weak or strong. `scripts/g2p_label.py` asks Claude about these, with the Message Batches API. The model gets small questions, and the dictionary gives the phonemes.

```bash
uv sync --locked --no-default-groups --group gpu --group dev --group label
L=".venv/bin/python scripts/g2p_label.py"
$L collect --data $D/g2p                  # the open questions
$L plan --data $D/g2p --group reading     # the requests and their cost
$L ask --data $D/g2p --group reading      # send, wait, keep the answers
$L accept --data $D/g2p                   # labelled.jsonl
```

Do the groups in this order. Each `plan` uses the answers of the groups before it.

| Group | Questions |
| --- | --- |
| `written`, `invent` | numbers, times, dates, units and abbreviations, in words |
| `reading` | the heteronyms |
| `stress`, `stress-2` | weak and strong forms, two times for "that" and "do" |
| `write` | new sentences for each reading that has few |
| `check` | the heteronyms of the new sentences, with no sign of the wanted reading |

- A group that is sent does not change. After a stop, run `ask` again: it gets the batch that is sent, and pays nothing more.
- Some questions are controls with a known answer. A type or a word with too many wrong controls gives no labels.
- `accept` writes `review.jsonl` (answers that differ), `readings.tsv` (the sentences of each reading) and `wrong.jsonl` (certain sentences where Claude does not agree with the rules; they are not in the training set).
- The labelled sentences come on top of the certain ones. One in 40 of those with a heteronym is in `heteronyms.jsonl`, and `evaluate` gives the accuracy of each reading.
- Our own texts are never sent.

## A voice that reads it

A voice reads the phonemes that it was trained on. The George voices up to v0.0.2-george read misaki's phonemes. Arm 44 is a fine-tune of v0.0.2-george that reads the phonemes of this G2P.

```bash
R=/home/lucas/fluff/aula-voice
# 1. The set with new phonemes and durations. On the RTX 2070.
.venv/bin/python -m aula_voice.data g2p --set $R/data/george/full-015-george \
  --g2p $R/runs/43-g2p-en-labels/g2p.safetensors --dictionary $R/data/g2p --out $R/data/george/full-016-george-g2p
# 2. Train, or go on with a stopped run.
bash scripts/arm44.sh $R/data/george/full-016-george-g2p $R/runs/41-george-unvoiced-noise/milestone-00050000.pt \
  $R/runs/44-george-new-g2p $R/runs/44-george-new-g2p.log
# 3. The listening texts of a checkpoint. Step 2 can run at the same time.
CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/render_clips.py $R/runs/44-george-new-g2p/milestone-00005000.pt \
  $R/data/george/full-015-george $R/runs/44-listen/wav --name arm44-5000 --probes \
  --g2p $R/data/george/full-016-george-g2p/g2p.safetensors
```

- **The set** (`src/aula_voice/data/g2pset.py`). The audio, the pitch labels and the split stay. A diphthong of two symbols shares the time that its one letter had.
- **The audio decides between two sounds.** The G2P and misaki do not always give a word the same sound. The aligner scores the two on the audio. misaki's sound takes the place of the G2P's when it fits clearly better. When no dictionary entry has the G2P's sound, misaki's also wins a tie. When no sound fits, the clip is left out. So a wrong word of the G2P does not teach the voice a wrong sound.
- **Weak forms are not compared.** "and" is always `ənd`, also where the voice says it strong.
- **The start** (`src/aula_voice/g2p/start.py`). Each symbol starts from the learned row of the same sound. The symbol can be another one: misaki writes the vowel of "cat" as `a`, and here it is `æ`.
- **Give the G2P one sentence at a time** (`src/aula_voice/g2p/read.py`). It is trained on single sentences, and it makes more errors on a longer text.

## What it cannot learn yet

- Names and other words that the dictionary does not have. Claude's phonemes for known names were not good enough (`word` group).
- A stressed word for contrast ("I said *on* the table").
