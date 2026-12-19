<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/kero-logo-white.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/kero-logo.png">
    <img src="assets/kero-logo.png" width="96" alt="Kero">
  </picture>
</p>

<h1 align="center">Kero 1.1 Kroha</h1>

<p align="center">
  <a href="https://huggingface.co/kero-ai/Kero1.1-kroha">Hugging Face</a> |
  <a href="https://t.me/kero_kz">Telegram</a>
</p>

<p align="center">
  <b>English</b> | <a href="README.ru.md">Русский</a>
</p>

Kroha is a small chat model for Russian and English that we are building from scratch at Kero Lab. We wrote the architecture, the tokenizer and the training code ourselves, nothing here is a fine-tune of another model

## What it does

Kroha talks on its own and goes to the web only when a question needs facts. It answers from what it found and puts [n] next to every claim. We keep world knowledge out of the weights on purpose, so the parameters go into language, dialog memory and search

A few things we care about:

- The whole conversation fits in the context, up to 524,288 tokens, and no tools are needed for that. At 512K the cache takes about 140 MB. A regular transformer of the same depth would need 8 GB
- Questions with several steps work. Ask "who founded Amazon and when is his birthday?" and Kroha writes a one-line plan, searches for the founder, then for the date, notes what it found and answers with sources. "Hi, how are you?" gets an answer without any search
- It is small: 267M parameters, around 150 MB in int4. The goal is a model that runs on a laptop CPU

## Architecture

![Kero 1.1 Kroha architecture](assets/architecture.png)

Kroha is a dense decoder-decoder (YOCO) with 32 layers, 768 wide.

The first 16 layers read the text up close. Eleven of them are short gated convolutions and five use sliding-window attention over the last 2048 tokens. When they are done, every token is written once into a shared memory: one KV cache with 2 heads of 64, int8, no positions.

The other 16 layers write the answer. They don't read the whole memory. A small indexer splits it into blocks of 64 tokens and picks the 32 blocks that matter right now, from anywhere in the conversation. On top of that each layer sees the last 1024 tokens and the pinned part: system prompt, notes about the user and the current search results. Blocks that contain rare words from the question get extra score, so a name or a number said an hour ago still comes back. These layers have no positional encoding, Canon convolutions bring word order back, and a sigmoid gate after attention keeps it from piling onto the first tokens.

Two more pieces:

- 2-gram and 3-gram hash tables (268M parameters) remember common token combinations. A token reads only four rows, so they cost almost nothing to run and can stay in regular RAM
- The tokenizer is ours: byte-level BPE, 65,536 tokens, trained on Russian, English and Kazakh, one token per digit. A Russian word takes 1.7 tokens on average, a Kazakh word 1.7 and an English word 1.4. Qwen3 with its 151K vocabulary needs 2.5 tokens for a Russian word and 4.9 for a Kazakh one

We train with Muon for the layer matrices and AdamW for the embeddings, on a WSD schedule. That lets us stop and pick training up again from any checkpoint

| | |
|---|---|
| Core parameters | 267M (216.8M without embeddings) |
| N-gram tables | 268M, lookup only |
| Layers | 16 self (11 conv + 5 SWA) + 16 cross |
| Context | 524,288 tokens |
| Cache at 512K | ~140 MB |
| Vocabulary | 65,536 |
| Languages | Russian, English, Kazakh later |

## News

- 2026-12-19: we published the architecture. Training is next

## Weights

Not released yet. They will appear on [Hugging Face](https://huggingface.co/kero-ai/Kero1.1-kroha) once training and evaluation are done

## Benchmarks

Coming with the weights

## License

Coming with the weights

## Citation

```bibtex
@misc{kero11kroha,
    title  = {{Kero 1.1 Kroha}: A Small From-Scratch Model with a 512K Context Window},
    author = {{Kero Lab}},
    month  = {December},
    year   = {2026}
}
```

## Contact

News and questions go to our [Telegram channel](https://t.me/kero_kz)
