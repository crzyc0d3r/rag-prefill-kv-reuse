"""Runs 1-4: four ways to build the same context cache, one question.

Every experiment decodes the identical question greedily; the only variable
is how the context cache was constructed. Any difference in the answer is
attributable to the cache alone.

  JOINT  one prefill over the whole context           -> reference answer
  NAIVE  per-chunk prefill at position 0, spliced     -> both failures
  POS    per-chunk prefill at true offsets, spliced   -> isolates lost
                                                         cross-attention
  FIX    per-chunk prefill chained through `past`     -> correct again, but
                                                         full prefill cost
"""

import torch

from toolkit import prefill, cat_caches, greedy


def build_joint(model, sc):
    """Run 1: single joint prefill. Correct positions, full cross-attention."""
    cache, _ = prefill(model, sc.joint_ids, 0)
    return cache


def build_naive(model, sc):
    """Run 2: every segment prefilled in isolation at position zero, then
    spliced. Both failures present: every chunk believes it begins the
    sequence, and none of them ever saw the others."""
    caches = []
    for ids, _true_offset in sc.segments:
        c, _ = prefill(model, ids, 0)
        caches.append(c)
    return cat_caches(caches)


def build_pos(model, sc):
    """Run 3: isolated prefills at each segment's *true* global offset, then
    spliced. Positional encoding is now correct; the chunks remain mutually
    blind. Whatever failure survives is missing cross-attention, nothing
    else. (This regime is what TurboRAG-style inference runs in, which is
    why it needs fine-tuning to tolerate the residual loss.)"""
    caches = []
    for ids, true_offset in sc.segments:
        c, _ = prefill(model, ids, true_offset)
        caches.append(c)
    return cat_caches(caches)


def build_fix(model, sc):
    """Run 4: thread the growing cache through `past`, so each chunk attends
    to the ones before it at its correct position. This is the joint prefill
    evaluated incrementally: it reproduces the reference answer and saves
    nothing - the expensive baseline, not a solution."""
    cache = None
    for ids, true_offset in sc.segments:
        cache, _ = prefill(model, ids, true_offset, past=cache)
    return cache


def run_all(model, tok, sc, max_new=16):
    builders = {
        "JOINT": build_joint,
        "NAIVE": build_naive,
        "POS": build_pos,
        "FIX": build_fix,
    }
    results = {}
    for name, fn in builders.items():
        cache = fn(model, sc)
        results[name] = greedy(model, tok, cache, sc.question, max_new=max_new)
    return results


def main(model, tok, sc, max_new=16):
    results = run_all(model, tok, sc, max_new=max_new)
    print("\n=== Runs 1-4: answer vs cache-construction strategy ===")
    for name in ("JOINT", "NAIVE", "POS", "FIX"):
        print(f"  {name:<6} -> {results[name]!r}")
    print(
        "\nExpected on a trained model: JOINT and FIX answer the two-hop "
        "question correctly; NAIVE and POS lose the second hop, because "
        "chunk 1 and chunk 3 never attended to each other."
    )
    return results
