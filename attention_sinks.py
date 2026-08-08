"""Attention sinks: the third failure, measurable only on trained weights.

Trained transformers dump attention they do not need onto the first tokens
of the sequence - attention sinks. In a normal forward pass this is
harmless: there is exactly one sink, at the true start. Stitch
independently prefilled chunks together and a sink forms at the start of
*every* chunk, pulling attention away from content tokens. That attention
distribution is one the model never saw during training.

Measurement: run the question tokens with ``output_attentions=True``,
average attention over layers and heads, and read off how much of the
query's attention lands on the first token of the sequence vs the first
token of each chunk.

Note: sinks are learned, not architectural. A randomly initialised model
(--smoke mode) shows a roughly uniform distribution instead - a null result
worth seeing, because it tells you sink experiments require pretrained
weights.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from toolkit import clone_cache, prefill


@torch.no_grad()
def query_attention_over_context(model, sc, cache):
    """Forward the question over ``cache`` and return the query tokens'
    attention mass over cached context positions, averaged across layers,
    heads, and query tokens."""
    _, out = prefill(
        model,
        sc.question,
        sc.offsets["question"],
        past=clone_cache(cache),
        output_attentions=True,
    )
    # each layer: [1, heads, S_query, L_context + S_query]
    per_layer = [a[0].mean(dim=0).mean(dim=0) for a in out.attentions]
    mass = torch.stack(per_layer).mean(dim=0)  # [L_context + S_query]
    return mass[: sc.context_len]


def sink_report(mass, sc):
    marks = {
        "tok0": 0,
        "chunk1_start": sc.offsets["c1"],
        "chunk2_start": sc.offsets["c2"],
        "chunk3_start": sc.offsets["c3"],
    }
    return {k: round(float(mass[v]), 4) for k, v in marks.items()}


def main(model, sc, ref_cache, naive_cache, out_dir="figures"):
    ref_mass = query_attention_over_context(model, sc, ref_cache)
    naive_mass = query_attention_over_context(model, sc, naive_cache)

    ref = sink_report(ref_mass, sc)
    naive = sink_report(naive_mass, sc)
    uniform = 1.0 / sc.context_len

    print("\n=== Attention sinks: query attention on boundary tokens ===")
    print(f"  uniform baseline ~ {uniform:.4f}")
    print(f"  REF   : {ref}")
    print(f"  NAIVE : {naive}")
    print(
        "\nExpected on a trained model: in the clean prefill nearly all sink "
        "attention lands on the true first token and chunk boundaries get "
        "almost nothing; in the naive stitch that single sink fractures "
        "into one per chunk."
    )

    os.makedirs(out_dir, exist_ok=True)
    labels = list(ref.keys())
    x = range(len(labels))
    w = 0.38
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([i - w / 2 for i in x], [ref[k] for k in labels], w, label="REF (joint)")
    ax.bar([i + w / 2 for i in x], [naive[k] for k in labels], w, label="NAIVE (stitched)")
    ax.axhline(uniform, ls="--", lw=0.8, c="grey", label="uniform")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylabel("mean attention mass from query tokens")
    ax.set_title("One sink vs a sink at every chunk boundary")
    ax.legend()
    fig.tight_layout()
    path = os.path.join(out_dir, "attention_sinks.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  figure -> {path}")
    return ref, naive
