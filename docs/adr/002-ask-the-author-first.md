# ADR-002: Ask the agent that writes the video before the G2P learns a reading

**Date:** 2026-12-24
**Status:** Accepted by the owner.

## Decision

When a written form can be read in two ways, or is rare, `aula check` warns the agent that writes the video, and the agent picks the words. This is the first choice. A rule in aula or a learned reading in our G2P must have a reason to be there. aula has the same decision in its ADR 60, "The agent that writes the video picks the words".

| Way | When | Example |
| --- | --- | --- |
| **Warning, by `aula check`** | Two readings are possible, or the form is rare | `3/4/2013`, `10 - 3` |
| Rule, in aula's text step | The form always has one reading and is very common | `5%`, `$20` |
| Learned, here | The sound is knowledge of the word, or comes from the sentence | "kubectl", "GPU", "read" |

## Why

The author of a video is an AI agent. It knows what the text means and can write it again at no cost. The G2P is small, and it sees only the characters. Each form that it does not have to learn leaves more of its size for the words.

## Consequences

- The G2P trains and is tested only on the texts that aula gives it: letters and sentence marks, one sentence at a time. A text that keeps a digit or a sign after aula's step goes out of the sets.
- The training sets have no rows that teach numbers, signs or file names as symbols.
- What aula's step must do better is changed in aula, never here.
- A word that the G2P does not know, or is not sure of, gets a doubt. aula shows the doubt to the agent as a warning.
