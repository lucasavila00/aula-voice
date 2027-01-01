# The neural G2P

The G2P turns a sentence into the phonemes that a voice reads. It is one small model for each language: English (en-GB), Portuguese (pt-BR) and Spanish (es-419). The code is `src/aula_voice/g2p/`.

The model, the trainer, the list of pronunciations, the filter of known words and the file format are the same for the three. Each language has its own symbols, rules and data. The sections about data and labels below are for English. [Portuguese and Spanish](#portuguese-and-spanish) has what is different.

## Use

```bash
D=/home/lucas/fluff/aula-voice/data
.venv/bin/python -m aula_voice.g2p.words --data $D/g2p-45      # the word list
.venv/bin/python -m aula_voice.g2p.data --data $D/g2p-45 --texts $D/texts/sources --aula /home/lucas/fluff/aula
bash scripts/g2p_train.sh                                   # train, or go on with a stopped run
.venv/bin/python -m aula_voice.g2p.choice <run>/g2p.safetensors --data $D/g2p-45     # after the training: the list of pronunciations and the known words
.venv/bin/python -m aula_voice.g2p.evaluate <run>/g2p.safetensors $D/g2p-45/en-GB/hard.jsonl --show 40
```

The source files must be in `$D/g2p-45/sources/`. `words.py` has their addresses, their SHA-256 and their licenses. kaikki.org and Tatoeba replace their files, so the copy on disk is the pin. `$D/g2p/` has the data of v0.0.1.

## The text that the model gets

aula changes a text before the G2P reads it. "D3.js costs $5." is "D three dot J S costs five dollars.": the numbers, the units and the signs are words, and each sentence is one text of the model. The training texts, the tests, the labels and the listening pages must have the same form.

- **`front/` is aula's own code**: a small Rust program with the crate of aula at one pinned commit (`rev` in `front/Cargo.toml`). [tools.md](tools.md#dependencies) has the rule of the pin.
- **`src/aula_voice/g2p/front.py` is the only way to it.** `inputs(texts, language)` gives the texts of the model for each text. No other code here cuts a text or puts a number in words.
- **A label is made from the text after the step.** `relabel.py` gives a labelled row its new text. The rules label it again, and the old label decides what they leave open ("read"). Rows that differ only in a number are one row.
- **A builder stops when a text of a set is not one that aula gives**, for example a text with a digit. `evaluate` refuses such a set too.
- To read a text with a model, call `read_texts(model, texts, language)` of `evaluate.py`.

A set has only letters and the marks of a sentence. aula says only the numbers and the letters of a word that it cannot read whole ("@a/b" is "a b"), and warns the author. `front.py` gives these words (`read`), so a row with one goes out. A row with a form that aula writes in another way ("dot ts", "nine am") goes out too (`NEVER` of `data.py`).

When the pin changes, make the sets again:

```bash
.venv/bin/python scripts/g2p_experiments/set_73_front.py <new folder>     # the English set: data/<new folder>
```

## The release

The English model is in the release [v0.0.17-george](https://github.com/lucasavila00/aula-voice/releases/tag/v0.0.17-george), with the voice that reads its hyphen. It is run 149 at step 4,000, with the list of pronunciations and the known words, in int8. Its symbols are those of v0.0.5 and the hyphen, so an older English voice must not read them. The model file has the license CC BY-SA 4.0, because it learns from Wiktionary and has a list from it; the code stays Apache 2.0.

```bash
.venv/bin/python -m aula_voice.g2p.int8 <run>/g2p-with-list.safetensors <release folder>/g2p.safetensors     # from fp16 to int8: 5.81 MB to 3.15 MB
```

The training has five parts: two of 10,000 steps at a learning rate of 1e-4, two for the hyphen, of 5,000 steps at 5e-5, and one of 4,000 steps at 5e-5 for the letter "A" at the start of a text. [The sets](#the-sets) says what each set has.

| Run | Start | Set |
| --- | --- | --- |
| 73 | v0.0.3 (run 56 at step 10,000) | `g2p-en-78` |
| 80 (v0.0.5) | Run 73 at step 10,000 | `g2p-en-79` |
| 140 | Run 80 at step 10,000 | `g2p-en-140` |
| 142 (v0.0.15-george) | Run 140 at step 5,000 | `g2p-en-142` |
| 149 (v0.0.17-george) | Run 142 at step 5,000 | `g2p-en-149` |

```bash
python -m aula_voice.g2p.train --data data/g2p-en-149/en-GB --out runs/149-letter-a/g2p --start runs/142-hyphen-alone/g2p/checkpoint-00005000.pt \
  --steps 4000 --learning-rate 5e-5 --warmup 200 --half-life 1200 --batch-slots 30000 --letter-repeats 3
```

The table has the texts that are all right. The models read the same texts, in the form that aula gives. The files are in int8. In all the rows but "Texts with a hyphen", a hyphen counts as a space. The first two rows count the sounds, and not the stress.

| Test | v0.0.5 | v0.0.15-george | v0.0.17-george |
| --- | ---: | ---: | ---: |
| Letters that start with "A" before "dot", at the start of a text ("A Y dot example") | not measured | 27 of 100 | 98 |
| The article before a letter there ("A Y axis is here.") | not measured | 100 of 100 | 100 |
| Texts with a hyphen | 0 of 373 | 352 | 354 |
| Words with a hyphen, each alone (the training has them only in sentences) | 269 of 300 | 293 | 293 |
| The same words with a full stop | 276 of 300 | 295 | 295 |
| Technical language | 425 of 509 | 419 | 421 |
| Sentences with tool names | 198 of 199 | 198 | 198 |
| Texts of aula's videos | 223 of 225 | 223 | 223 |
| Sentences | 3,005 of 3,038 | 3,010 | 3,006 |
| Short sentences | 392 of 400 | 394 | 394 |
| Sentences with a word of two pronunciations | 4,605 of 4,886 | 4,610 | 4,614 |
| Letters in sentences | 780 of 785 | 778 | 778 |
| Hard sentences | 70 of 71 | 71 | 70 |
| Corrected words and rules | 31 of 31 | 31 | 31 |
| Words that it never saw | 58 of 106 | 62 | 61 |
| Names that it never saw | 24 of 38 | 24 | 24 |

Known faults: some words with a hyphen are wrong alone. "A" and one letter before another word can be the article: "A B testing" is "uh B testing", as in "A T shirt". Some rare names are wrong ("Dijkstra"). The pronoun "I" can get a stress ("the gate I opened"). "q", "z" and "w" alone are wrong, because a small letter has too few slots for its name. The model card has the full list.

To make the set of such a run, give `words.py` and `data.py` the new folder, and `data.py` also `--before <the train.jsonl of the last run>`. The [Portuguese part](#the-numbers) has the training command.

## The model

- The input is the characters of a sentence. The output is one string of phonemes, spaces and punctuation.
- A transformer reads the characters. Then each character gives a few slots, and each slot gives one symbol or nothing (CTC). There is no loop over the output.
- A symbol is a space, a hyphen (English only), a mark, a consonant, or a whole vowel with its stress (`ˈəʊ`). So no slot can give a half of a vowel. The header has the list of symbols (`symbols`).
- The model file (`g2p.safetensors`) has the characters, the symbols and the sizes in its header. The trainer writes fp16.
- `int8.py` makes the file of a release, for the three languages: each weight with two or more axes is int8, with one scale for each output channel in the tensor `<name>.scale`. This is the "i8" of the voice files, and the same code writes it. `load_model` and aula read both forms.

## The list of pronunciations

Each slot chooses its symbol alone. Where the model hesitates between two pronunciations, a word can get a part of each: "router" as /ɹˈauːtə/. So the model file has a list of the words with more than one pronunciation, and the output of such a word is always one of the list (`choice.py`).

1. The word is the part of the output between two spaces or hyphens that has most of the slots of the word.
2. Each pronunciation in the list gets a score: its chance (CTC) in these slots.
3. The best one replaces the sounds of the word. The punctuation stays.

- The list has the words that have more than one pronunciation in the dictionary and that are in labelled sentences: about 400 words, 19 KB. The rare words of the dictionary are not in it, because the model did not learn when each pronunciation is right.
- "Read" and "bass's" use the entries of "read" and "bass". A word in capitals ("LEAD") does not. A word that is not in the list does not change.
- The small words ("that", "to", "have") are not in the list: with them, the output is a little worse.
- The list comes from Wiktionary, so its license is CC BY-SA 4.0, as for the model file.
- The trainer does not use the list. `python -m aula_voice.g2p.choice` makes it from the data and puts it in the header of the model file, as `readings`.

## The words that can be wrong

The model gives phonemes for each word, also for a word that it never saw. About half of these are wrong. So `phonemes()` (`model.py`) gives the phonemes of the text and a list of its words. Each word has its text, its place in the text, its phonemes and a doubt:

| Doubt | Meaning |
| --- | --- |
| `new` | The word is not in the training. |
| `unsure` | The word is in the training, but the model gives these phonemes less than half of the chance, or they cannot be a word (/ɹˈn/). |
| none | No sign of an error. The phonemes can still be wrong. |

- **A known word is a word in the text of a training row**: the word list, the sentences and the made rows. "Cat", "cat" and "cat's" are one word. A word in capitals ("NATO") is another word than the same word in small letters. The held-out test words are not known.
- The known words are a filter (Bloom) in the model file: about 260 KB, with no text. It knows each word of the training. It also takes about 1 in 100 other words for a known one.
- The bits of a word: the 64-bit FNV-1a hash of its UTF-8 bytes has a low and a high half of 32 bits. Bit `n` (0 to 6) is at `(low + n × high) mod size`. The lowest bit of a byte is the first.
- The chance is the CTC score of the whole word in its slots. It is a much better sign than the slot with the lowest chance.
- A word can be a word when it has consonants and whole vowels only, each stress mark is before a vowel, and it has one main stress at most. The vowels are the symbols of the header that also exist with a stress mark. So `Shape` (`choice.py`) makes this rule for each language from its symbols.
- A model file from the trainer has no filter. Then no word is `new`.

## The phonemes of English

- `ʧ` and `ʤ` are one character. A diphthong is two (`eɪ`, `əʊ`, `aɪ`, `aʊ`, `ɔɪ`, `ɪə`, `ɛə`, `ʊə`).
- `ˈ` and `ˌ` are directly before the vowel, not before the syllable: `əbˈaʊt`.
- The accent has no r after a vowel (`kˈɑː`), and no linking r.
- `-` is in the place of the space where the text has a hyphen between two spoken words: "word-for-word" is `wˈɜːd-fə-wˈɜːd`. A word that is said as one has none: "Wi-Fi" is `wˈaɪfaɪ`. A hyphen with a space or a mark beside it ("pre- and post-") gives only the space in the labels.
- The text is one sentence, up to 240 characters.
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

## The data of English

| Part | Source | License |
| --- | --- | --- |
| Common words | Britfone | MIT |
| Other words, heteronyms, parts of speech | English Wiktionary (kaikki.org) | CC BY-SA 4.0 and GFDL |
| A second source for words that the dictionary lacks | misaki's British lists | Apache 2.0 |
| A check of the sounds, not in the data | WikiPron | CC BY-SA 4.0 and GFDL |
| Sentences | Tatoeba | CC BY 2.0 FR |
| Sentences | Common Voice 17 | CC0 |
| Sentences | LibriTTS-R | CC BY 4.0 |
| Sentences | `texts/` of this repository | ours |
| Sentences with a heteronym | Wikipedia | CC BY-SA 3.0 and GFDL |
| Sentences with a heteronym | Stack Exchange (Common Pile) | CC BY-SA 3.0 and 4.0 |
| Sentences with a programming word or a name from code | Stack Exchange (Common Pile) | CC BY-SA 3.0 and 4.0 |
| Sentences with a programming word | Claude Haiku (`texts/g2p/programming_en.txt`) | ours |
| Sentences with a heteronym | Project Gutenberg (Common Pile) | public domain |

- **Two lists have the words that a person chose.** They take the place of the dictionary. `texts/g2p/words_en.tsv` has the tools, the technical words, the abbreviations, the endings of file names, and corrected readings. `texts/g2p/one_reading_en.tsv` has the words whose two pronunciations do not differ in meaning ("syringes"), with the one that stays.
- **A sentence label is made from the word list, and only when each word is certain.** If one word can have two sounds and the rules of `sentences.py` do not decide, the sentence goes to `unsure.jsonl`.
- `inflect.py` makes regular forms ("-s", "-ed", "-ing") of words in the dictionary. A corrected word in `words_en.tsv` also corrects its regular forms: "locate" gives "located". So the list has only the base word.
- "Update" is a noun or a verb. The words next to it decide. If they do not decide, the sentence has no label.
- `letters` in a text are read by name: see [Letters](#letters).
- `frames.py` makes technical sentences: it puts versions, file names, tools, amounts and abbreviations in the slots of sentences that Claude wrote. The values are as a person writes them ("v1.4"), then the sentence goes through the text step.
- The frames in `texts/g2p/readings_en.tsv` give one pronunciation of a word ("The trade winds meet near the equator.").
- A word in capitals is the same word ("THE END", "a NULL value"), if it is not an abbreviation in the word lists. The data has copies of its rows with a word, or the full sentence, in capitals.
- Sentences about Tom also have a title and a family name in his place ("Mr Jackson").
- A word has one main stress. When a source gives two, the last one stays.
- `names.jsonl` in the data folder has words that the dictionary lacks, where two sources agree: misaki's word lists, the British spelling, two known words in one, and Claude.
- "C P U" with spaces is one word, the same as "CPU". Small letters with spaces ("dot s v g") are one word each.
- `texts/g2p/hard_en_review.txt` has the hard sentences that a person must decide.

### Letters

"A" is the article or the letter, and "I" is the word or the letter. `sentences.py` decides from the place:

| Text | Reading |
| --- | --- |
| "Option A", "from A to B", "A is true" | the letter |
| "A cat sat", "A USB fan" | the article, `ə` |
| "A P I", "G A M." | letters, with one main stress on the last one |
| "I read A Good Life" | not certain, so no label |

- Letters with spaces at the start of a sentence, with words after them, are not certain when the first one is "A" or "I".
- The rows with the source `letters` have made texts of two to five letters, half of them with a full stop, and the sentences of `texts/g2p/frames_en.tsv` with each letter after many nouns, and with an abbreviation after the article.
- Portuguese and Spanish have the same rule. There, the letters that are also a word are "A", "E", "O" and "A", "E", "O", "U", "Y".

### The tests

No training row has these sentences or words. The sentences in `$D/<folder>/tests/` stay the same in each new set. When a list or a rule corrects a label, `corrected.jsonl` has the old and the new one.

| File | What it measures |
| --- | --- |
| `sentences.jsonl` | new sentences with known words |
| `heteronyms.jsonl` | the reading of each heteronym, and the mixes of two readings |
| `technical.jsonl` | the sentences of `texts/g2p/technical_en.tsv` |
| `aula.jsonl` | the sentences of aula's narration. A person must still check the labels in `texts/g2p/aula_en_review.tsv` |
| `hard.jsonl` | the sentences of `texts/g2p/hard_en.tsv`, with the support of each label |
| `letters.jsonl` | the letters of `texts/g2p/letters_en.tsv`: "A" and "I" after a noun, in a group and as the article |
| `corrections.jsonl` | the sentences of `texts/g2p/corrections_en.tsv`: words and rules whose old label was wrong |
| `words.jsonl`, `names.jsonl` | words that no training row has in any form. This is a small test: one family of words in 1,500, and one in 180 for the names |
| `new_words.jsonl`, `new_names.jsonl` | 1,000 words and 500 names that no training row has in any form. Each is rare in the sentences, and two sources give it the same pronunciation (`new_words()` of `data.py`) |

### The copies on R2

R2 keeps only what belongs to something that we released or published: its weights, its data set and what is needed to make it again.

| What | On R2 | SHA-256 |
| --- | --- | --- |
| The data of run 43 (`en-GB/` and `dictionary.jsonl`), with each request to Claude and each answer | `r2:aula-voice/sets/g2p-en-43.tar.zst` | `99aaa3321bc2bdf6d54de3b3512bf32bba0d9072c72c5b4e5a0ad9cd762bb0eb` |
| The source files (`sources/`), and the Portuguese and Spanish data (`later-pt-es/`) | `r2:aula-voice/sets/g2p-sources.tar.zst` | `bb20f78c92c4d3398447d030d6a2ab2d998ed0f50fb864893b3dbb43a19d9861` |
| The data of run 44 (`en-GB/`, `dictionary.jsonl`, `names.jsonl`, `tests/`, `sources/`), with each request to Claude and each answer | `r2:aula-voice/sets/g2p-en-44.tar.zst` | `a67f8c456f36fe0351e90b31f2dd023356a24cc754f248ff04d46b71d5f9222d` |
| The data of run 45 (`en-GB/`). The word list, the tests, the sources and the labels are those of run 44 | `r2:aula-voice/sets/g2p-en-45.tar.zst` | `98dd1d358d3e6aceb2084061cf9c5361769e1dd72f9b90b3eef12c31f1efa7ff` |
| Run 42 at 40,000, trained without the labels from Claude | `r2:aula-voice/runs/42-g2p-en/milestone-00040000.pt` | `67d4b0e30c8276147441e0c4243a9314fa8a2d980cd81090365eb476cc362f20` |
| Run 43 at 40,000, trained with the labels from Claude | `r2:aula-voice/runs/43-g2p-en-labels/milestone-00040000.pt` | `c9fe5862ba71fe0a9d7fc1644ccca34395d494c46907a5f5f0aa9511f73932ca` |
| Run 45 at 40,000, the release v0.0.2. The folder also has the released model file | `r2:aula-voice/runs/45-g2p-en/milestone-00040000.pt` | `ec91abfd5177aca1da66e0510ae6c13084b4969c2c51235d69892a94bf35dea7` |
| The Portuguese data of run 52 (`dictionary.jsonl`, `frequency.json`, `tests/`, `sources/`, `pt-BR/`), with each request to Claude and each answer | `r2:aula-voice/sets/g2p-pt-52.tar.zst` | `845ab7b3b2002fc2f089b0a52ed5a29cd8c97638cfcc6dea8a909faf69cc176e` |
| Portuguese run 47 at 40,000 | `r2:aula-voice/runs/47-g2p-pt/milestone-00040000.pt` | `ff8f5a7ff1f85ec4f93afea74925406a681d5b809e9eeec24fd9ab9cc28eab7b` |
| Portuguese run 52 at 10,000, the release v0.0.1-aula-nn-g2p-pt-br. The folder also has the released model file | `r2:aula-voice/runs/52-g2p-pt/milestone-00010000.pt` | `187f87b7e5bb01c12ae11b67da4601a773660aad0a676ff5a6963dc927ebae7b` |
| The Spanish data of run 51, with the same parts (`es-419/`) | `r2:aula-voice/sets/g2p-es-51.tar.zst` | `0f78ad6dbc6ef73be9ed07ee688c96b75c409c3bc58bb97d497f7c559fc169d2` |
| Spanish run 46 at 40,000 | `r2:aula-voice/runs/46-g2p-es/milestone-00040000.pt` | `26c390122e90fb182bcb64591ed82732b63f8ea5755fade0debb5796424df780` |
| Spanish run 51 at 10,000, the release v0.0.1-aula-nn-g2p-es-419. The folder also has the released model file | `r2:aula-voice/runs/51-g2p-es/milestone-00010000.pt` | `b5eb8e8994774b8c24160e0e236c73c9063359b3a721d947252890ecc2fec8ad` |
| The data of run 56 (`en-GB/`, the word list, the tests) | `r2:aula-voice/sets/g2p-en-56.tar.zst` | `227557ed67dd268bf95779cc51aecb4e48c2e22d73d061448b4c2a5412a14d80` |
| The accepted labels of run 56 (`en-GB/label/`) | `r2:aula-voice/sets/g2p-en-56-labels.tar.zst` | `c8481debabf2f97193895e166109baebe458a48fdc86702dc57e68ad9fc28b40` |
| Run 56 at 10,000, the release v0.0.3. The folder also has the released model file | `r2:aula-voice/runs/56-g2p-en/milestone-00010000.pt` | `61dfe6454eb82c839aae6fcfb5f64ebd2d1f9a757f2d88d025a4bcef53911b08` |
| The data of run 80 (`en-GB/` with its labels, the word list, the tests). It does not have `aula.jsonl` | `r2:aula-voice/sets/g2p-en-79.tar.zst` | `373f6301467c8d601109ead195ea6dded4bf9586b2de63743a524d4a044508a1` |
| Run 80 at 10,000, the releases v0.0.4 and v0.0.5 | `r2:aula-voice/runs/80-small-last/checkpoint-00010000.pt` | `08f91588ecd3262c1f986e507906ca24578d3ea411ef35371028a35c719a65ae` |
| Run 142 at 5,000, the release v0.0.15-george | `r2:aula-voice/runs/142-hyphen-alone/g2p/milestone-00005000.pt` | `04fe2f89586d4cfe4e206e2a6aa85a6be63dbdce0f7a7495da50b98bbeac502d` |
| Run 149 at 4,000, the release v0.0.17-george | `r2:aula-voice/runs/149-letter-a/g2p/milestone-00004000.pt` | `7625b3b8f54d7ccb32b46e76454204ecd7ada43ea1ee0c0cbae42a8a586142c5` |
| The Portuguese data of run 54 (`pt-BR/`, the word list, the tests) | `r2:aula-voice/sets/g2p-pt-54.tar.zst` | `f992022de9f0b5c2c663e6a5095518c79bba8840cf913a592ca3d77fed4f8270` |
| Portuguese run 54 at 10,000, the release v0.0.2-aula-nn-g2p-pt-br. The folder also has the released model file | `r2:aula-voice/runs/54-g2p-pt/milestone-00010000.pt` | `b4f7270eadd1c96f93cc823c61da1ae268078414b3ed2a1543741a261a1668b5` |
| The Spanish data of run 55, with the same parts (`es-419/`) | `r2:aula-voice/sets/g2p-es-55.tar.zst` | `5315c3961888ee6310ee5e4cb1cb23c8a704dd864f8ace0c0f57cb63378cf171` |
| Spanish run 55 at 10,000, the release v0.0.2-aula-nn-g2p-es-419. The folder also has the released model file | `r2:aula-voice/runs/55-g2p-es/milestone-00010000.pt` | `67b99e312e946c069bcf73fb1f4f19d358bcb577335c089a88fb29f5330ace5f` |
| The Spanish data of run 186, with the same parts (`es-419/`) | `r2:aula-voice/sets/g2p-es-186.tar.zst` | `99b971312ab153e8851a471cd1a31ba891f53d9e4d4fc91fd8a647ace70a2078` |
| Spanish run 186 at 10,000, the G2P of v0.0.4-jorge. The folder also has the released model file | `r2:aula-voice/runs/186-g2p-es-sh/milestone-00010000.pt` | `7f91dded19e707fb72b473758f2896ea444d7a14315a2f29717208ae55a4186a` |

Unpack the sets of run 43 and the source files into `$D/g2p/`. The sets of runs 44 and 45 have their own folder: `$D/g2p-fixes/` and `$D/g2p-45/`. The second needs links to `dictionary.jsonl`, `names.jsonl`, `tests/`, `sources/` and `en-GB/label/` of the first. `aula.jsonl` comes from aula at commit `c42a8fdf6`: another commit gives another file.

## The labels from Claude for English

The rules do not decide each word: "read" can be now or in the past, and "that" can be weak or strong. `scripts/g2p_label.py` asks Claude about these, with the Message Batches API. The model gets small questions, and the dictionary gives the phonemes.

```bash
uv sync --locked --no-default-groups --group gpu --group dev --group label
L=".venv/bin/python scripts/g2p_label.py"
$L collect --data $D/g2p-45                  # the open questions
$L plan --data $D/g2p-45 --group reading     # the requests and their cost
$L ask --data $D/g2p-45 --group reading      # send, wait, keep the answers
$L accept --data $D/g2p-45                   # labelled.jsonl
```

Do the groups in this order. Each `plan` uses the answers of the groups before it.

| Group | Questions |
| --- | --- |
| `reading` | the heteronyms |
| `stress`, `stress-2` | weak and strong forms, two times for "that" and "do" |
| `write` | new sentences for each reading that has few |
| `check` | the heteronyms of the new sentences, with no sign of the wanted reading |
| `same`, `same-2` | which pronunciations of a word differ in meaning. A person makes `one_reading_en.tsv` from the answers |
| `write-weak`, `check-weak` | the same as `write` and `check` for the readings in `weak.tsv`, up to 1,000 sentences each |
| `reading-weak` | the words that a list gives two pronunciations after the first round |
| `frame` | technical sentences with slots |
| `name`, `name-2` | the phonemes of words that the dictionary lacks. `names` then writes `names.jsonl` |

- A group that is sent does not change. After a stop, run `ask` again: it gets the batch that is sent, and pays nothing more.
- Some questions are controls with a known answer. A type or a word with too many wrong controls gives no labels.
- `accept` writes `review.jsonl` (answers that differ), `readings.tsv` (the sentences of each reading) and `wrong.jsonl` (certain sentences where Claude does not agree with the rules; they are not in the training set).
- The labelled sentences come on top of the certain ones.
- Our own texts are never sent.

## The labels from an encoder for English

`scripts/g2p_reader.py` gives labels at no cost. It trains a pretrained encoder, [DeBERTa v3 base](https://huggingface.co/microsoft/deberta-v3-base) (MIT), on the labels that we have. The encoder reads a sentence and gives a chance to each pronunciation that the dictionary has for a word. It never writes phonemes. It is a tool for the data: aula does not get it.

| Step | What it does |
| --- | --- |
| `rows`, `train` | The questions with an answer from the training set, and the training on the GPU |
| `measure` | The held-out tests, and the lowest chance of each word from which 99% of its answers are right |
| `relabel` | New labels for the words of `LIKE`, which had one pronunciation in the dictionary ("deserts") |
| `correct` | Changes a training label when the encoder is sure of another one |
| `texts`, `label` | New sentences with a heteronym from the open sources, and their labels |

- The encoder is right for 98% of the heteronyms of the test, and for 99.9% of those where it is sure. A row with an answer that is not sure goes out.
- The rare pronunciation of a word comes first. The common one gets at most four times its rows.
- No sentence that is close to a test sentence is in a step.
- "Invalid" and "learned" get only their usual pronunciation (`ONLY`). The encoder gives the other one too often.

## The experiments for a better English model

Each run changes one thing against the base, run 60. [Issue 207](https://github.com/lucasavila00/aula-voice/issues/207) has the reason for each run and its results.

### The sets

| Set | Rows | What it is | How to make it |
| --- | ---: | --- | --- |
| `g2p-en-60` | 1,489,065 | The data of v0.0.3, without the words of `new_words` and `new_names` | `words.py`, then `data.py`, as for run 56 |
| `g2p-en-63` | 1,736,642 | The base with the labels that the encoder corrects, and the new sentences that it labels | `g2p_reader.py correct` and `label`, then `set_63.py` |
| `g2p-en-64` | 1,589,521 | The base and 100,456 rare words of misaki | `set_64.py g2p-en-60 g2p-en-64` |
| `g2p-en-65` | 1,837,098 | The sets 63 and 64 together | `set_65.py` |
| `g2p-en-74-front` | 1,517,148 | The set 63 with the texts that aula gives to the model | `set_73_front.py g2p-en-74-front` |
| `g2p-en-75` | 1,599,188 | The set `74-front` and technical language: programming words, abbreviations and names from code | `set_72.py rows`, then `set_72.py set g2p-en-74-front g2p-en-75` |
| `g2p-en-78` | 1,680,000 | The set 75, short whole texts (a letter or a word alone with each mark, and 9,000 sentences of 2 to 5 words), and sentences for the words that a released model read badly | `set_78.py open`, then `set_78.py set g2p-en-75 g2p-en-78` |
| `g2p-en-79` | 1,705,000 | The set 78, the 1,500 words and names of the tests `new_words` and `new_names` with their sentences, more copies of the short texts that a model read badly, and sentences with a small "w" and with "read" (`frames_letters_read_en.tsv`). It has no `new_words` and no `new_names` test | `set_79.py g2p-en-78 g2p-en-79` |
| `g2p-en-140` | 1,704,442 | The set 79 with the hyphen in the phonemes of 74,197 rows | `set_140.py g2p-en-79 g2p-en-140` |
| `g2p-en-142` | 1,768,299 | The set 140 and 63,859 rows that are only a word with a hyphen. It has the test `alone` | `set_142.py g2p-en-140 g2p-en-142` |
| `g2p-en-149` | 1,787,474 | The set 142, and 19,175 rows with "A" at the start of a text: the letter before other letters and "dot" ("A Y dot example"), and the article before one letter and a noun ("A Y axis is vertical.") | `set_149.py g2p-en-142 g2p-en-149` |

The sets 60 to 65 have texts with digits: `evaluate` refuses their tests.

`set_72.py set <base> <new>` adds the technical rows to any set whose texts are those of aula. One programming word in eight is only in the test `programming`. Each row has the form that aula writes: "main dot R S", "nine AM", "for example". A row with a digit or a sign goes out.

The sets are in `data/<set>/` on the computer that trains.

`texts/g2p/tests_en/` has the two new tests, the test of technical language (`programming.tsv`, each line read by an agent), and the old and new label of each test row that a list or a rule corrected.

```bash
D=/home/lucas/fluff/aula-voice/data; W=/home/lucas/fluff/aula-voice/runs/61-reader; PY=.venv/bin/python; export PYTHONPATH=src
$PY -m aula_voice.g2p.words --data $D/g2p-en-60
$PY -m aula_voice.g2p.data --data $D/g2p-en-60 --texts $D/texts/sources --aula $D/g2p-aula-texts-53 --before $D/g2p-45/en-GB/train.jsonl
# The encoder: the steps at the top of scripts/g2p_reader.py. Then the sets:
$PY scripts/g2p_experiments/set_63.py
```

### The runs

`scripts/g2p_experiments/queue.txt` has the command of each run, and `queue.sh` runs them one after the other. One run takes 1.5 to 5 hours on the RTX 2070.

| Script in `scripts/g2p_experiments/` | What it does |
| --- | --- |
| `measure.sh <run>` | All that a finished run needs: the lists, int8, the tests, the speed |
| `compare.py` | The tests of two or more models, with the rows won and lost and the chance that this is luck (sign test) |
| `speed.py` | Milliseconds for a sentence on one CPU thread |
| `equal_steps.py` | Runs at equal steps, from their logs |
| `won_and_lost.py` | The words that one model wins and loses |
| `hyphens.py` | The phonemes of 25 phrases with a hyphen and with a space |
| `training_rows.py` | Is a model right on its own training rows? |
| `loops.py` | A looped model with another number of loops |
| `page.py` | The page to listen to |
| `save.sh` | For a release: copies a set or a run to a new path on R2 and compares the SHA-256 |

## A voice that reads it

A voice reads the phonemes that it was trained on. [v0.0.3-george](https://github.com/lucasavila00/aula-voice/releases/tag/v0.0.3-george) reads the phonemes of this G2P: it is arm 44 at step 5,000, a fine-tune of v0.0.2-george. The later releases of George read them too. The other releases read misaki's phonemes.

`student_config.g2p` in the `config.json` of a release says which phonemes the voice reads. `"aula-en"` is the symbols and the conventions of "The phonemes of English", and not a version of the G2P. A release without it reads misaki's. aula's engine refuses a name that it does not know.

A voice depends on the symbols and the conventions of "The phonemes of English". A new version of the G2P can correct words, but it must keep these, or the voice needs a new training.

```bash
R=/home/lucas/fluff/aula-voice
# 0. The model file with its list of pronunciations.
cp $R/runs/44-g2p-en-fixes/g2p.safetensors $R/data/george/g2p-44.safetensors
.venv/bin/python -m aula_voice.g2p.choice $R/data/george/g2p-44.safetensors --data $R/data/g2p-fixes
# 1. The set with new phonemes and durations. On the RTX 2070.
.venv/bin/python -m aula_voice.data g2p --set $R/data/george/full-015-george \
  --g2p $R/data/george/g2p-44.safetensors --dictionary $R/data/g2p-fixes --out $R/data/george/full-016-george-g2p
# 2. Train, or go on with a stopped run.
bash scripts/arm44.sh $R/data/george/full-016-george-g2p $R/runs/41-george-unvoiced-noise/milestone-00050000.pt \
  $R/runs/44-george-new-g2p $R/runs/44-george-new-g2p.log
# 3. The listening texts of a checkpoint. Step 2 can run at the same time.
CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/render_clips.py $R/runs/44-george-new-g2p/milestone-00005000.pt \
  $R/data/george/full-015-george $R/runs/44-listen/wav --name arm44-5000 --probes \
  --g2p $R/data/george/full-016-george-g2p/g2p.safetensors
```

- **The set** (`src/aula_voice/data/g2pset.py`). The audio, the pitch labels and the split stay. A diphthong of two symbols shares the time that its one letter had.
- **The audio decides between two sounds.** The G2P and misaki do not always give a word the same sound. The forced aligner scores the two on the audio. misaki's sound takes the place of the G2P's when it fits clearly better. When no dictionary entry has the G2P's sound, misaki's also wins a tie. When no sound fits, the clip is left out. So a wrong word of the G2P does not teach the voice a wrong sound.
- **Weak forms are not compared.** "and" is always `ənd`, also where the voice says it strong.
- **The start** (`src/aula_voice/g2p/start.py`). Each symbol starts from the learned row of the same sound. The symbol can be another one: misaki writes the vowel of "cat" as `a`, and here it is `æ`.
- **The G2P reads each sentence alone**, as aula gives it (`read_texts` of `evaluate.py`).

## Portuguese and Spanish

The code is `src/aula_voice/g2p/romance/`. `portuguese.py` and `spanish.py` have all rules of a language, and the other files are the same for both.

```bash
C=pt-BR; D=/home/lucas/fluff/aula-voice/data/g2p-pt         # or es-419 and g2p-es
.venv/bin/python -m aula_voice.g2p.romance.dictionary --language $C --data $D      # the word list
.venv/bin/python -m aula_voice.g2p.romance.data --language $C --data $D --aula /home/lucas/fluff/aula
DATA=$D/$C OUT=<run> bash scripts/g2p_train.sh
.venv/bin/python -m aula_voice.g2p.choice <run>/g2p.safetensors --data $D --language $C
.venv/bin/python -m aula_voice.g2p.evaluate <run>/g2p.safetensors $D/$C/words.jsonl --show 40
```

`evaluate` also prints the doubts: the words that are `new` and `unsure`, and how many of the wrong words and of the broken words have a doubt.

### The releases

[v0.0.3-aula-nn-g2p-pt-br](https://github.com/lucasavila00/aula-voice/releases/tag/v0.0.3-aula-nn-g2p-pt-br) is Portuguese run 54 at step 10,000, in int8 (3.31 MB). [v0.0.2-aula-nn-g2p-pt-br](https://github.com/lucasavila00/aula-voice/releases/tag/v0.0.2-aula-nn-g2p-pt-br) is the same model in fp16 (5.96 MB). It starts from run 52 at step 10,000 (v0.0.1). The voice v0.0.2-pt-br reads its phonemes.

[v0.0.3-aula-nn-g2p-es-419](https://github.com/lucasavila00/aula-voice/releases/tag/v0.0.3-aula-nn-g2p-es-419) is Spanish run 55 at step 10,000, in int8 (3.73 MB). [v0.0.2-aula-nn-g2p-es-419](https://github.com/lucasavila00/aula-voice/releases/tag/v0.0.2-aula-nn-g2p-es-419) is the same model in fp16 (6.38 MB). It starts from run 51 at step 10,000 (v0.0.1). The voice v0.0.3-es-419 reads its phonemes.

[v0.0.4-jorge](https://github.com/lucasavila00/aula-voice/releases/tag/v0.0.4-jorge) has the Spanish G2P with the "sh" of Buenos Aires: run 186 at step 10,000, in int8. It starts from run 55 at step 10,000 and reads the same texts, with the new sound in their labels (`accented` of `sentences.py`). No other release of a voice has it.

Runs 54 and 55 add the [letters](#letters) and the corrected words. The symbols are the same. The model cards have the known faults. The model files have the license CC BY-SA 4.0. The table has the texts and words that are all right, with the corrected labels of the tests. Run 186 is measured in int8, against labels with the "sh".

| Test | pt, run 52 | pt, run 54 | es, run 51 | es, run 55 | es, run 186 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Letters | 47 of 228 | 227 | 42 of 229 | 229 | 229 |
| Corrected words and rules | 4 of 31 | 30 | 2 of 19 | 17 | 17 |
| Sentences | 2,992 of 3,000 | 2,995 | 2,992 of 3,000 | 2,995 | 2,994 |
| Technical sentences | 99 of 101 | 101 | 94 of 98 | 95 | 97 |
| Rare numbers | 36 of 36 | 36 | 32 of 36 | 34 | 35 |
| Hard sentences | 59 of 60 | 59 | 48 of 50 | 49 | 49 |
| Cues of aula's narration | 24 of 24 | 24 | 17 of 24 | 24 | 24 |
| Words that it never saw | 646 of 654 | 648 | 874 of 875 | 874 | 874 |
| Names that it never saw | 194 of 212 | 194 | 152 of 166 | 151 | 151 |
| Sentences with a word of two pronunciations | 4,801 of 4,957 | 4,829 | | | |

Known faults:

- **Portuguese:** the letter "O" between a noun and a verb ("O vagão O chegou"), "que" before a colon, and some words with two pronunciations ("forma", "formas").
- **Spanish:** the name "Sean", and an amount with a comma and "kg". Run 55 reads "laser" with no stress. Run 186 reads it right, but "el código 201" is "doscientas uno", "Vladímirovna" and "LiveJournal" get one stress too many, and "Playfair" has a wrong vowel. Both drop the "y" of "yml". aula has its own reading for that word.

### The word list

1. The spelling gives the possible pronunciations of a word. Spanish has one for almost each word. Portuguese has more, because the spelling does not show if a stressed e or o is open or closed.
2. Wiktionary says which one is right. Its grammar gives the sounds of the forms: "comprou" is a past of "comprar".
3. Two lists have the words that a person chose, and they take the place of the others: `texts/g2p/words_<language>.tsv` and `readings_<language>.tsv` (the words with two pronunciations). The sound is a spelling of the same language: "browser" is "bráuzer". To change how a word sounds, change its line and build again.

| Part | Source | License |
| --- | --- | --- |
| Words, sounds, grammar | English Wiktionary (kaikki.org) | CC BY-SA 4.0 and GFDL |
| Sentences | Tatoeba | CC BY 2.0 FR |
| Sentences | Common Voice 17 | CC0 |
| Sentences | `texts/` of this repository | ours |

`corpora.py` has the addresses and the SHA-256 of the files. eSpeak NG is only for a comparison: no label comes from it.

### The symbols

The voices of today read the phonemes of eSpeak NG. These tables give our symbol for each of them. A phoneme that is not in a table is the same in both.

**Portuguese.** Vowels: `a ɛ e i ɔ o u`, the weak final `ɐ ɪ ʊ`, and the nasal `ɐ̃ ẽ ĩ õ ũ`. Consonants: `b d f j k l m n p s t v w x z ɡ ɲ ɾ r ʃ ʎ ʒ ʤ ʧ j̃ w̃`.

| eSpeak NG (pt-br) | Ours | Example |
| --- | --- | --- |
| `tʃ`, `dʒ` | `ʧ`, `ʤ` | tia `ʧˈiɐ`, dia `ʤˈiɐ` |
| `æ` at the end | `ɐ` | casa `kˈazɐ` |
| `y` at the end | `ɪ` | noite `nˈojʧɪ` |
| `ʊ` at the end; after a vowel | `ʊ`; `w` | livro `lˈivɾʊ`; mau `mˈaw` |
| `eɪ`, `aɪ`, `oɪ`, `ɔɪ`, `uɪ`, `ɛɪ` | `ej`, `aj`, `oj`, `ɔj`, `uj`, `ɛj` | lei `lˈej` |
| `x` | `x` (the strong r) | carro `kˈaxʊ` |
| `r` at the end of a word, `ɾə` before a consonant | `r` | amor `ɐmˈor`, porta `pˈɔrtɐ` |
| `ɾ`, and `r` after a consonant | `ɾ` | caro `kˈaɾʊ`, prato `pɾˈatʊ` |
| `ɐ̃ŋ`, `ɐ̃m`, `ɐ̃n` | `ɐ̃` | campo `kˈɐ̃pʊ` |
| `eɪŋ` in a word; at its end | `ẽ`; `ẽj̃` | tempo `tˈẽpʊ`; bem `bˈẽj̃` |
| `iŋ`, `oŋ`, `om`, `ũŋ` | `ĩ`, `õ`, `ũ` | fim `fˈĩ`, com `kõ`, um `ũ` |
| `ɐ̃ʊ̃`, `ɐ̃y`, `õj` | `ɐ̃w̃`, `ɐ̃j̃`, `õj̃` | mão `mˈɐ̃w̃`, mãe `mˈɐ̃j̃`, põe `pˈõj̃` |
| `lj` | `ʎ` | filho `fˈiʎʊ` |
| `aː` | `a` | à `a` |

**Spanish.** Vowels: `a e i o u`. Consonants: `b d f j k l m n p s t w x ɡ ɲ ɾ r ʃ ʝ ʧ`. The marks `¿` and `¡` are symbols too: a voice that does not know them drops them.

| eSpeak NG (es-419) | Ours | Example |
| --- | --- | --- |
| `β`, `ð`, `ɣ` | `b`, `d`, `ɡ` | lado `lˈado` |
| `ɛ`, `ɔ` | `e`, `o` | perro `pˈero` |
| `ŋ` | `n` | banco `bˈanko` |
| `tʃ` | `ʧ` | leche `lˈeʧe` |
| `jj`, `ʎ`, `dʒ` | `ʃ` for ll and y; else `ʝ` | calle `kˈaʃe`, hielo `ʝˈelo` |
| `eɪ`, `aɪ`, `oɪ`, `aʊ`, `eʊ` | `ej`, `aj`, `oj`, `aw`, `ew` | rey `rˈej` |
| `i`, `u` before a vowel, with no accent | `j`, `w` | barrio `bˈarjo` |
| `pː` | `p` | |

### The accent

**Portuguese** has the accent of São Paulo and of the national news.

- "ti", "di", and "te", "de" at the end are `ʧ` and `ʤ`. So is a t or a d before a consonant, with no vowel in between: advogado `aʤvoɡˈadʊ`.
- A final e is `ɪ`, and a final o is `ʊ`. A vowel before the stress keeps its letter: `menˈinʊ`, not `minˈinʊ`.
- An r at the end of a syllable is `r`: the voice decides how it sounds. An l there is `w`: Brasil `bɾazˈiw`.
- "ei" keeps its glide: dinheiro `ʤiɲˈejɾʊ`. "Faz", "mês" and "nós" get no glide.
- A stressed a before m, n or nh is `ɐ̃`: cama `kˈɐ̃mɐ`.
- A final s is `z` before a vowel or a voiced consonant, when there is no pause: as amigas `az ɐmˈiɡɐs`.

**Spanish** has the accent of Latin America, with the "sh" of Buenos Aires for ll and y.

- ll and y are `ʃ`: calle `kˈaʃe`, yo `ʃˈo`. The word list has `ʝ` there, and `local` of `spanish.py` makes the change. Only "hie-" (hielo `ʝˈelo`) and a foreign j (Java `ʝˈaba`) keep `ʝ`. The recordings of Jorge have `ʝ`, so their labels keep it (the G2P of run 55): the G2P gives `ʃ` to him only when he speaks.
- c, z and s are `s`. b and v are `b`. An r at the end of a syllable is `ɾ`.
- `b`, `d` and `ɡ` have no soft variants: the voice makes them from the place in the word.
- "hie-" is `ʝe`, and "hue-" is `we`. x is `ks`, but `x` in "México" and "Texas".

**English words in a sentence** sound as people say them in that language: "commit" is `komˈiʧɪ` in Portuguese and `kˈomit` in Spanish. The word lists have each of them.

### The numbers

The [text step of aula](#the-text-that-the-model-gets) says the numbers, also for these languages. The rules here read what the step leaves: some short forms ("Srta.", "pág."; `SHORT` of `portuguese.py` and `spanish.py`), and the ends of file names that have a vowel and are letters ("main ponto py"; `SPELLED` of `sentences.py`).

The frames of `texts/g2p/frames_<language>.tsv` have the numbers that sentences seldom have: "a 2ª etapa", "-5 °C", "1.500.000 linhas". The test of these forms is `texts/g2p/numbers_<language>.tsv`.

To teach new rows to a trained model, start a new run from its last checkpoint:

```bash
DATA=$D/$C OUT=<new run> STEPS=10000 bash scripts/g2p_train.sh --start <run>/milestone-00040000.pt \
  --learning-rate 1e-4 --warmup 500 --half-life 3000 --letter-repeats 5
```

Build the new set with `--before <the train.jsonl of the last run>`. It keeps the characters of the model. A row whose label is not the old one gets the source `corrected`. `--letter-repeats` is for the rows `letters` and `corrected`.

### The labels from Claude

`scripts/g2p_label_romance.py` asks Claude, as for English. The groups are `pilot`, `reading`, `write`, `check` and `frame`, in this order.

| | Portuguese | Spanish |
| --- | --- | --- |
| Sentences from the sources with a label | 5,672 | none: no word has two pronunciations |
| New sentences, about 290 for each pronunciation | 54,501 | none |
| Technical sentences with slots | 6,000 | 6,000 |
| Right controls | 3,391 of 3,402 (99.7%) | |
| Cost in USD | 16.93 | 1.39 |

### The rules for small words and names

- **"que", "porque", "se" and "de"** keep the weak sound before a comma, a colon, a dash or a bracket: "que, na prática" is `kɪ`. The strong form stays at the end ("o quê?") and in "por que,".
- **"tch"** is one sound in Portuguese: tcheco `ʧˈɛkʊ`.
- **The plural of a word in `words_<language>.tsv`** comes from its singular: "caches", "logins", "firewalls".
- **"case"** is the verb after a pronoun ("ela se case", `kˈazɪ`) and the noun after an article ("o case", `kˈejzɪ`).
- **Lee, Sean, Miles, Pete, Cole, Rice and Pope** are names in Spanish when they are not the first word, or when the next word has a capital. "Lee" as the first word is always the verb.

### What the rules leave out

A sentence with a word that has no certain sound stays in `unsure.jsonl` and is not in the training. Most of these words are names and foreign words. The rules do not decide "desse" and "deste" as forms of "dar" ("se ele me desse"), and always read them as "of this".

### The voices that read it

Arm 48 (Portuguese) and arm 49 (Spanish) are fine-tunes of the Dora voices on the symbols of this G2P. `student_config.g2p` is `"aula-pt"` or `"aula-es"`. The steps for Portuguese:

```bash
R=/home/lucas/fluff/aula-voice; S=$R/data/sets
# 1. New texts, and the teacher's recordings of them. On the CPU.
.venv/bin/python scripts/intonation_romance.py --language pt-BR --set $S/pt-br-001-kokoro-f0-phonevoice-durfix \
  --g2p-data $R/data/g2p-pt --aula <aula clone> --out $R/data/texts/intonation-pt-br.jsonl
.venv/bin/python -m aula_voice.data phonemes --language pt-BR --texts $R/data/texts/intonation-pt-br.jsonl \
  --aula <aula clone> --kokoro $R/data/kokoro --out $S/intonation-pt-br-kokoro-f0
.venv/bin/python -m aula_voice.data phonevoice --set $S/intonation-pt-br-kokoro-f0 --out $S/intonation-pt-br-kokoro-f0-phonevoice
.venv/bin/python -m aula_voice.data durfix --set $S/intonation-pt-br-kokoro-f0-phonevoice \
  --out $S/intonation-pt-br-kokoro-f0-phonevoice-durfix
# 2. The labels of the old and the new recordings in the symbols of the G2P, then one set.
.venv/bin/python -m aula_voice.data symbols --set $S/pt-br-001-kokoro-f0-phonevoice-durfix --out $S/pt-br-002-kokoro-g2p-base
.venv/bin/python -m aula_voice.data symbols --set $S/intonation-pt-br-kokoro-f0-phonevoice-durfix --out $S/pt-br-002-kokoro-g2p-new
.venv/bin/python -m aula_voice.data merge --set $S/pt-br-002-kokoro-g2p-base --part $S/pt-br-002-kokoro-g2p-new --out $S/pt-br-002-kokoro-g2p
# 3. Train, or go on with a stopped run. On the RTX 2070.
SHORT_CRITIC=$R/runs/41-george-unvoiced-noise/milestone-00050000.pt bash scripts/arm48.sh $S/pt-br-002-kokoro-g2p \
  $R/runs/pt-br-smoke/milestone-00070000.pt $R/runs/48-dora-pt $R/runs/48-dora-pt.log
```

- **The old recordings** (`pt-br-001-kokoro-f0-phonevoice-durfix`, and `es-419-001-kokoro-f0-phonevoice-durfix` for Spanish) are not on R2. The sets that came from them are: `pt-br-002-kokoro-g2p` and `es-419-002-kokoro-g2p`.
- **The label is the sound that the teacher said.** The teacher (Kokoro) read the phonemes of eSpeak NG. A table (`espeak.py`) changes these letters to our symbols. No G2P runs, so where eSpeak NG was wrong, the label has the wrong sound too. The voice learns the true sound of each symbol.
- **Sounds with no symbol.** A clip with such a sound is left out (`θ` in "Python", `h` in "hardware").
- **The new texts.** The old recordings have few questions, short replies and exclamations. They also never have the marks `— … ( )`, or the Portuguese "muito" as the G2P writes it (`mˈũj̃tʊ`). For the new texts, the rules and the dictionary of the G2P give the phonemes of the text that aula gives to it, and `espeak.teacher` writes them for Kokoro.
- **The second stress.** eSpeak NG writes `ˌ` on the first syllables of almost each long word. The G2P does not, so the label does not have it, and the voice learns the rhythm from the place in the word.

#### Portuguese: v0.0.2-pt-br is step 10,000

The recipe is `scripts/arm48.sh`: arm 44 of George, with a learning rate that halves every 10,000 steps. The run was planned for 20,000 steps. The owner listened to step 10,000 and chose it, so the run stopped at step 18,351.

Each cell has two numbers: 96 validation clips of the old recordings / validation clips of the new texts. The numbers compare the voice with the teacher. The voice of today reads the phonemes of eSpeak NG.

| Voice | Spectrum (mel) | STFT | Pitch error (semitones) | Pitch steps (teacher = 1) | Length error |
| --- | --- | --- | --- | --- | --- |
| v0.0.1-pt-br | 0.208 / 0.223 | 0.640 / 0.675 | 0.70 / 0.80 | 0.71 / 0.87 | 0.016 / 0.033 |
| Step 5,000 | 0.198 / 0.198 | 0.579 / 0.590 | 0.63 / 0.56 | 0.86 / 1.07 | 0.017 / 0.022 |
| **Step 10,000** | 0.195 / 0.194 | 0.572 / 0.580 | 0.89 / 0.90 | 0.89 / 1.03 | 0.015 / 0.022 |

- **The pitch error at step 10,000 is higher** than at step 5,000 and than that of v0.0.1-pt-br. On the 13 texts of the listening page, the mean pitch is 0.5 semitones higher than at step 5,000 and 0.2 higher than in v0.0.1-pt-br.
- On all 597 validation clips, the pitch error is 0.86 at step 10,000. It is 0.64 to 0.69 at the steps 4,000, 6,000, 8,000, 12,000, 14,000, 16,000 and 18,000.

| File on R2 | SHA-256 |
| --- | --- |
| `r2:aula-voice/sets/pt-br-002-kokoro-g2p.tar.zst` | `310d6fceb066aac91be96729b5d905a7520ed03dc101750be3878f78c27e7376` |
| `r2:aula-voice/runs/48-dora-pt/milestone-00010000.pt` | `3015a3bc5d32f385fcb22330b819f05eb520b013f72383c5d662cbc7b8fe073a` |

#### Portuguese: v0.0.3-pt-br is arm 82

Arm 82 teaches the head of v0.0.2-pt-br the rule of the fast movement of the envelope, for 5,000 steps ([docs/model.md](model.md), "A voice learns its own rule"). It takes about 30 minutes on an RTX 2070. The durations, the pitch and the voicing stay. The owner compared it with v0.0.2-pt-br on 10 sentences and chose it. The equalizer of the release is flat: it is there to be edited.

```bash
bash scripts/arm81.sh $S/pt-br-002-kokoro-g2p $R/runs/48-dora-pt/milestone-00010000.pt $R/runs/82-dora-pt-learns-rule
uv run --frozen python -m aula_voice.release $R/runs/82-dora-pt-learns-rule/milestone-00005000.pt out/ --eq scripts/pt_br_eq.json
```

| File on R2 | SHA-256 |
| --- | --- |
| `r2:aula-voice/runs/82-dora-pt-learns-rule/milestone-00005000.pt` | `734e676646e367bff9d3b83664b3fcd223fc51fc036337ef3e5c691c3b18ce25` |

#### Portuguese: v0.0.4-pt-br is arm 90

Two small networks make the pitch and the lengths of the sounds from noise, as in v0.0.9-george ([docs/model.md](model.md), "The predictor that samples"). Arm 87 trains the first one, from arm 82, and arm 90 the second one. All other weights are those of v0.0.3-pt-br.

```bash
bash scripts/arm84.sh $S/pt-br-002-kokoro-g2p $R/runs/82-dora-pt-learns-rule/milestone-00005000.pt $R/runs/87-dora-pt-flow
bash scripts/arm89.sh $S/pt-br-002-kokoro-g2p $R/runs/87-dora-pt-flow/milestone-00060000.pt $R/runs/90-dora-pt-durations
uv run --frozen python -m aula_voice.release $R/runs/90-dora-pt-durations/best.pt out/ --eq scripts/pt_br_eq.json
```

| File on R2 | SHA-256 |
| --- | --- |
| `r2:aula-voice/runs/87-dora-pt-flow/milestone-00060000.pt` | `24a84fa2d839624156398bb6577577f926f9659fe399a9529b8510fd91ef1a57` |
| `r2:aula-voice/runs/90-dora-pt-durations/milestone-00020000.pt` | `2ec2b17586439da61f97c0b481eacc85d94a1d57ebb6d87b69f783318967e7ea` |

#### Spanish: v0.0.3-es-419 is step 10,000

The recipe is the same script, `scripts/arm48.sh`. It starts from step 90,000 of `es-419-smoke` (v0.0.2-es-419) and reads the set `es-419-002-kokoro-g2p`. In the steps for Portuguese, use `--language es-419`, `$R/data/g2p-es` and the `es-419` names. The owner listened to step 10,000 and chose it, so the run stopped at step 10,475.

| Voice | Spectrum (mel) | STFT | Pitch error (semitones) | Pitch steps (teacher = 1) | Length error |
| --- | --- | --- | --- | --- | --- |
| v0.0.2-es-419 | 0.200 / 0.213 | 0.611 / 0.640 | 0.62 / 0.72 | 0.86 / 0.87 | 0.014 / 0.029 |
| Step 5,000 | 0.195 / 0.193 | 0.563 / 0.574 | 0.57 / 0.51 | 0.92 / 0.79 | 0.018 / 0.018 |
| **Step 10,000** | 0.191 / 0.187 | 0.556 / 0.561 | 0.64 / 0.51 | 0.98 / 0.82 | 0.019 / 0.019 |

- **Worse than v0.0.2-es-419:** the length error and the pitch error on the old recordings, and the pitch steps on the new texts.
- On all 712 validation clips, the pitch error is 0.61 at step 10,000. It is 0.56 to 0.58 at the steps 4,000, 6,000 and 8,000.

| File on R2 | SHA-256 |
| --- | --- |
| `r2:aula-voice/sets/es-419-002-kokoro-g2p.tar.zst` | `9f1e0ec965e54cd953fce00d9857b6d0fe8c35dccaacd03d21ffc73a5c91718f` |
| `r2:aula-voice/runs/49-dora-es/milestone-00010000.pt` | `0dbc0269ae88c89f4511b6e88f62197db16c0d994a404d64fa8626714a8bca77` |

#### Spanish: v0.0.4-es-419 is arm 83

Arm 83 teaches the head of v0.0.3-es-419 the rule of the fast movement of the envelope, for 5,000 steps ([docs/model.md](model.md), "A voice learns its own rule"). It takes about 30 minutes on an RTX 2070. The durations, the pitch and the voicing stay. The owner compared it with v0.0.3-es-419 on 10 sentences and chose it. The equalizer of the release is flat: it is there to be edited.

```bash
bash scripts/arm81.sh $S/es-419-002-kokoro-g2p $R/runs/49-dora-es/milestone-00010000.pt $R/runs/83-dora-es-learns-rule
uv run --frozen python -m aula_voice.release $R/runs/83-dora-es-learns-rule/milestone-00005000.pt out/ --eq scripts/es_419_eq.json
```

| File on R2 | SHA-256 |
| --- | --- |
| `r2:aula-voice/runs/83-dora-es-learns-rule/milestone-00005000.pt` | `1895810a1a4b99c5a73ee0796399d9841813c856ce7d1a79802e155d8b3cc06a` |

#### Spanish: v0.0.5-es-419 is arm 91

Two small networks make the pitch and the lengths of the sounds from noise, as in v0.0.9-george ([docs/model.md](model.md), "The predictor that samples"). Arm 88 trains the first one, from arm 83, and arm 91 the second one. All other weights are those of v0.0.4-es-419.

```bash
bash scripts/arm84.sh $S/es-419-002-kokoro-g2p $R/runs/83-dora-es-learns-rule/milestone-00005000.pt $R/runs/88-dora-es-flow
bash scripts/arm89.sh $S/es-419-002-kokoro-g2p $R/runs/88-dora-es-flow/milestone-00060000.pt $R/runs/91-dora-es-durations
uv run --frozen python -m aula_voice.release $R/runs/91-dora-es-durations/best.pt out/ --eq scripts/es_419_eq.json
```

| File on R2 | SHA-256 |
| --- | --- |
| `r2:aula-voice/runs/88-dora-es-flow/milestone-00060000.pt` | `da8310bdc2ccc96a41eda8b6f1d673f544afc8a4050e1f92fdc697887ef0763a` |
| `r2:aula-voice/runs/91-dora-es-durations/milestone-00020000.pt` | `174ee184fc1c9a766d85610795386f7f8384517f043f55c18d987550ad74f43b` |

## What it cannot learn yet

- Many names. Two equal answers of Claude are right for 96.6% of the known names (912 of 944), and the limit is 97%. So a name is in the data only when a second source has the same sounds.
- A stressed word for contrast ("I said *on* the table").
