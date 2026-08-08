# RAG Prefill Latency and Non-Prefix KV-Cache Reuse

A hands-on lab showing **why the prefill stage dominates RAG latency**, why
the standard fix (prefix caching) recovers almost nothing for RAG
workloads, and what actually works. Everything runs on CPU with a small
instruct model; every claim is demonstrated by breaking a real model's
answer and then repairing it.

## The problem in one paragraph

A production RAG prompt feeds thousands of retrieved tokens to the model,
and attention compute scales with the *square* of input length, so the
model reading the chunks costs far more than finding them. Serving engines
mitigate this with automatic prefix caching (hash each KV block together
with its entire prefix; reuse on exact match), but RAG produces shared
*sets* of chunks, not shared *prefixes*: rerankers reorder aggressively, so
two semantically identical queries retrieve the same documents in different
orders and hit rate collapses toward zero. The obvious alternative — 
precompute each chunk's KV cache once and splice at request time — fails
for three distinct reasons:

1. **Positional dependency.** RoPE rotates keys by absolute position, so a
   chunk cached at position 0 carries wrong geometry when replayed at
   position 500. *Repairable*: the rotation is known and invertible.
2. **Missing cross-attention.** A chunk prefilled in isolation never
   attended to the chunks that precede it at serving time; that
   information was never computed and no transform of the stored tensors
   recovers it. *Only recomputation helps.*
3. **Repeated attention sinks.** Trained models dump spare attention onto
   the first tokens of a sequence. Stitch independently prefilled chunks
   and a sink forms at the start of *every* chunk — a distribution the
   model never saw in training.

Every published technique in this space (stable reordering, dummy-prefix
precompute, [TurboRAG](https://arxiv.org/abs/2410.07590),
[CacheBlend](https://arxiv.org/abs/2405.16444),
[EPIC](https://arxiv.org/abs/2410.15332), CacheClip,
[RAGCache](https://arxiv.org/abs/2404.12457)) is an answer to one or more
of these three failures.

## What the experiments show

The scenario: three retrieved chunks with invented entities and a two-hop
question. *Zorbex is in Mirelle* (chunk 1), *Mirelle is in Kaltania*
(chunk 3), with a distractor chunk between them. Correct answer:
**Kaltania**. Because the entities are invented, the model cannot lean on
memorized facts — the answer must be assembled across chunks at inference
time.

| Run | Cache construction | Position | Cross-attn | Answer (trained model) |
|-----|--------------------|----------|------------|------------------------|
| 1 JOINT | one prefill over the whole context | correct | full | **Kaltania** (reference) |
| 2 NAIVE | per-chunk prefill at position 0, spliced | wrong | none | Mirelle (hop lost) |
| 3 POS   | per-chunk prefill at true offsets, spliced | correct | none | Mirelle (still lost) |
| 4 FIX   | chained prefill through `past` | correct | full | **Kaltania** — but full prefill cost |
| 5 SELECTIVE | POS cache + repair top-deviation tokens | correct | partial | **Kaltania** at ~10% budget |

Run 5 is the punchline: rank context tokens by how far their reused keys
drifted (1 − cosine vs a correct computation, measured at one early
layer), repair only the top ~10%, and the two-hop answer comes back.
Spending the same budget on *random* tokens fails even at 50%. It is not
how much you recompute that matters — it is *which tokens*. That selection
rule is exactly what CacheBlend runs in production (see
`lmcache_cacheblend.py`).

Two more measurements make the failures visible directly in the tensors:

* **Layer-wise key divergence** (`figures/key_divergence.png`): chunk-3
  keys, POS vs JOINT. Cosine similarity is exactly 1.0 at layer 0 (layer-0
  keys come straight from embeddings, which attend to nothing) and drifts
  down with depth as the missing cross-attention compounds.
* **Attention sinks** (`figures/attention_sinks.png`): with a joint
  prefill, sink attention concentrates on the true first token (~0.28 vs a
  ~0.007 uniform baseline on the trained model); in the naive stitch it
  fractures into four roughly equal sinks, one per chunk boundary.

## Code map

| File | Responsibility |
|------|----------------|
| `toolkit.py` | The three primitives everything else invokes: `prefill` (RoPE angle decoupled from cache write position via `position_ids` vs `cache_position`), `cat_caches` (pure tensor splice), `greedy` (deterministic decode from a cloned cache). Plus model loading, cache-layout compat, and deviation/similarity measurement helpers. |
| `scenario.py` | The invented-entity multi-hop scenario: prefix, three chunks, question, and the ground-truth absolute offset of every segment. |
| `run_experiments.py` | Runs 1–4: the four cache builders (JOINT / NAIVE / POS / FIX) and the answer comparison. |
| `selective_recompute.py` | Run 5: deviation ranking at an early layer, token patching, budget sweep, random-selection baseline. |
| `key_divergence.py` | Per-layer key cosine between POS and JOINT caches for chunk 3, plus figure. |
| `attention_sinks.py` | Query-attention mass at sequence start vs chunk boundaries, REF vs NAIVE, plus figure. |
| `main.py` | CLI orchestrator: `--stage`, `--model`, `--smoke`, `--max-new`. |
| `lmcache_cacheblend.py` | Production reference: the same selection rule served by CacheBlend via [LMCache](https://github.com/LMCache/LMCache) on vLLM (needs a GPU; guarded imports). |

## How the pieces fit

```mermaid
flowchart TD
    SC["scenario.py\nprefix + 3 chunks + 2-hop question\n(+ true offsets)"] --> PF

    subgraph TK["toolkit.py — the three primitives"]
        PF["prefill(ids, start_pos, past)\nRoPE angle decoupled from storage slot"]
        CC["cat_caches\npure tensor splice"]
        GD["greedy\ndeterministic decode"]
    end

    PF -->|"one pass, true positions"| JOINT["JOINT cache\n(reference)"]
    PF -->|"isolated at pos 0"| CC
    PF -->|"isolated at true offsets"| CC
    PF -->|"chained via past"| FIX["FIX cache"]
    CC --> NAIVE["NAIVE cache"]
    CC --> POS["POS cache"]

    JOINT --> GD
    NAIVE --> GD
    POS --> GD
    FIX --> GD
    GD --> ANS["run_experiments.py\nanswers, runs 1–4"]

    JOINT --> DEV["selective_recompute.py\nrank by key deviation @ layer 1\npatch top-k, sweep budget"]
    POS --> DEV
    DEV --> GD

    JOINT --> KD["key_divergence.py\nper-layer key cosine + figure"]
    POS --> KD
    JOINT --> AS["attention_sinks.py\nsink mass + figure"]
    NAIVE --> AS
```

## Run it

```bash
pip install -r requirements.txt

# full study (downloads Qwen/Qwen2.5-0.5B-Instruct once, ~1 GB; CPU is fine)
python main.py

# individual stages
python main.py --stage answers
python main.py --stage selective
python main.py --stage divergence
python main.py --stage sinks

# offline smoke test: tiny random-weights model, no downloads.
# Validates the machinery, not the answers. Two invariants hold even with
# random weights: JOINT == FIX exactly (the chained prefill reproduces the
# joint one), and layer-0 key similarity == 1.0. The sinks stage shows the
# expected null result - sinks are learned, so a random model has none.
python main.py --smoke
```

The model is loaded in fp32 with eager attention on purpose: the
experiments rank tokens by small key deviations (half-precision rounding
noise sits at the same scale), and the sink measurement needs
`output_attentions=True`, which fused attention kernels cannot provide.

For the production-scale version of run 5 on a GPU:

```bash
pip install vllm lmcache
python lmcache_cacheblend.py
```

## When this work is worth doing

Cache reuse pays off in proportion to **chunk recurrence** — how often the
same chunks appear across different requests. Log retrieved chunk IDs over
a representative window and measure two numbers: *chunk recurrence* (share
of retrieved chunks seen in an earlier request) and *set recurrence*
(share of requests whose entire retrieved set matched an earlier one,
order included). Prefix caching exploits only the second; non-prefix reuse
exploits the first, and the gap between them is the size of the
opportunity. Also instrument embedding / retrieval / rerank / prefill
separately first: if prefill is not your largest term, none of this moves
your numbers. And validate on *multi-hop* slices — single-hop factoid
benchmarks tolerate independent caching and will hide exactly the failure
these experiments make visible.

## References

* [CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion](https://arxiv.org/abs/2405.16444) (EuroSys 2025 best paper)
* [TurboRAG: Accelerating Retrieval-Augmented Generation with Precomputed KV Caches](https://arxiv.org/abs/2410.07590)
* [Efficient Streaming Language Models with Attention Sinks (StreamingLLM)](https://arxiv.org/abs/2309.17453)
* [EPIC: Efficient Position-Independent Caching](https://arxiv.org/abs/2410.15332)
* [RAGCache: Efficient Knowledge Caching for RAG](https://arxiv.org/abs/2404.12457)
* [Efficient Memory Management for LLM Serving with PagedAttention (vLLM)](https://arxiv.org/abs/2309.06180)
* [LMCache](https://github.com/LMCache/LMCache) — ships the production CacheBlend implementation
* CacheClip and Span Queries — further reading on shared-prefix collapse and sink repair in non-prefix reuse
