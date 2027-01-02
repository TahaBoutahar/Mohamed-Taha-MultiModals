# MaintDoc — external reranker evaluation

**Decision** — retain the default search and offer the trained model in Part 2 for comparison

| Ranking method | First out of 100 | Recall@5 | nDCG@5 | MRR@10 |
|---|---:|---:|---:|---:|
| EmbeddingGemma | 78 | 95% | 0.8740 | 0.8499 |
| MaintDoc | 80 | 94% | 0.8744 | 0.8556 |
| Original | 44 | 79% | 0.6319 | 0.5900 |
| Adapted | 57 | 82% | 0.7008 | 0.6728 |

The preferred answer moved into first place on 13 more questions overall compared with the original cross-encoder — the default MaintDoc method still led by 23 questions

## What was measured

[Mechanics Stack Exchange corpus](https://huggingface.co/datasets/flax-sentence-embeddings/stackexchange_titlebody_best_voted_answer_jsonl) from the Flax Sentence Embeddings project, community authors and voters — file mechanics.stackexchange.com.jsonl.gz — use subject to the dataset card and source attribution terms

We selected 1,000 distinct English question and answer pairs after length and contact-pattern filtering, shuffled with seed 42 — the reference is the top-voted answer, with competing answers mined by word overlap within each split

800 training, 100 validation and 100 test examples — question and answer duplicates were excluded after normalization — this is a separate external benchmark with no technician review and no claim about accuracy on French manuals or photographs

Each test query retrieved 18 candidates from 100 test answers using EmbeddingGemma — all methods ranked the same candidates, without adding back missed answers — MaintDoc combines lexical and vector scores using the default weights

## Training

[Multilingual MiniLM cross-encoder](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1) — Apple MPS, pairwise softplus loss, AdamW, learning rate 1e-5, batch size 8, maximum length 192, frozen embeddings and first eight transformer layers, 7,246,081 trainable parameters

| Epoch | Training loss | Validation loss |
|---|---:|---:|
| Initial | — | 0.5213 |
| 1 | 0.6179 | 0.4246 |
| 2 selected | 0.5228 | 0.3870 |

The checkpoint was selected using validation loss before scoring the test set — the tokenizer emitted a model-family warning on reload, so the original and reloaded token IDs were compared across all 1,000 question and answer pairs and matched

## Local use

Open Part 2 with `python launch.py 2 --provider ollama` and select **Mechanics** — training is unnecessary when a checkpoint already exists under `~/.maintdoc/part2/mechanics/`

Only to reproduce training from scratch, use the Part 2 dependencies, running Ollama and the local EmbeddingGemma model

```bash
python -m pip install -r requirements_part2.txt
ollama pull embeddinggemma:latest
MAINTDOC_PROVIDER=ollama MAINTDOC_EMBEDDINGS=ollama python -m maintdoc.part2.mechanics --train
```

Source and model revisions are pinned in the script — each run creates its own model, split indices, training history and test report

Model SHA-256 — `0ba56e278f0aec2137fb628b6852dd20adc118902f4776023d14fded46df8757`
