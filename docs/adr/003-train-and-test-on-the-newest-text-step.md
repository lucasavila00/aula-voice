# ADR-003: The G2P trains and is tested on the newest text step of aula

**Date:** 2026-12-24
**Status:** Accepted by the owner.

## Decision

Each new training set, test and listening page takes its texts from the newest text step of aula, with all its fixes. We select it with a commit hash of the aula repository: `rev` in `front/Cargo.toml`.

- The commit can be the head of an open pull request. We do not wait for the merge or for a release.
- When a fix of the text step is pushed in aula, the hash moves here at once.
- Before a training starts, the hash has all the fixes that we know. The set is built with that hash.
- All models in one table are measured on the same texts, from the same hash. When the hash moves, the older models are measured again.
- A result names the hash.

## Why

aula writes numbers, signs, file names and abbreviations as words before the G2P gets the text. This repository exists only for aula. If a set or a test uses other texts, the model learns forms that it never gets, and we look at faults that aula does not have.

This occurred two times. A listening page gave the G2P the raw text "D3.js", which aula never does. Later, models were measured with an old hash, when the correction was already in an open pull request of aula.

## Consequences

- A training that is not started yet waits for its new set, or another training goes first.
- A training that runs can finish on its old set. Its result says so.
- After the merge in aula, the hash moves to the commit on `main`.
