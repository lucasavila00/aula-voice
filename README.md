# aula-voice

A small text-to-speech model for [aula](https://github.com/lucasavila00/aula): Kokoro v1.0's voice `bf_emma`, distilled into a model of about 8.5M parameters that runs in a web browser.

aula narrates its videos in the browser. Kokoro (82M parameters, about 330 MB) sounds good but takes long to download. tiny-voca (4.5M parameters) is small, but its voices are poor. This repository trains a student model with tiny-voca's body and a better sound head, on speech that Kokoro makes.

- [The plan](https://github.com/lucasavila00/aula-voice/issues/1) (issue #1): the goal, the data, the compute, and the decisions. Each part of the work has its own open issue.
- [Agents](./AGENTS.md): the rules for the agents that work here.
- [Listen to the training runs](https://lucasavila00.github.io/aula-voice/): probe texts spoken by run 0, run 1 and Kokoro at each 10k steps, and the loss charts (made by `aula_voice.listen` from `listen/`).
- The research and the decision: [aula#405](https://github.com/lucasavila00/aula/issues/405) and [aula#413](https://github.com/lucasavila00/aula/issues/413).

## Status

Nothing is trained yet. The work is tracked in this repository's issues.

## License

The code is Apache-2.0 ([LICENSE](./LICENSE)). The training code starts from [tiny-voca](https://github.com/n4ze3m/tiny-voca) (Apache-2.0), and its notice will be kept in `NOTICE`. The model is trained on speech from [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (Apache-2.0).
