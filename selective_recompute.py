"""Run 5: deviation-guided selective recomputation.

Full reuse is cheap and wrong; full recompute is correct and expensive. The
useful move is to fix only the tokens that matter - and to let the model
itself say which ones those are.

Procedure
---------
1. Keep the cheaply reused, position-corrected cache (the POS cache).
2. Score every context token by how far its reused *keys* have drifted from
   a correct computation, measured at one early layer:
   ``deviation = 1 - cosine(k_reused, k_correct)``.
   Deviation measured early predicts deviation at later layers well enough
   to rank by, which is what makes the whole thing affordable.
3. For a given budget, replace the K/V of only the top-deviation tokens,
   leaving every other token's reused cache untouched.
4. Sweep the budget, and compare against a random-selection baseline.

Honest caveat (same as the study this reproduces): to isolate the
*selection* question, the corrected K/V for chosen tokens are borrowed from
the joint prefill we happen to have. A production system recomputes those
tokens against the assembled cache instead - that is precisely what
CacheBlend does, via its LMCache implementation. What this experiment
establishes is which tokens to spend the budget on: ranked by deviation, a
~10% budget typically restores the correct two-hop answer, while the same
budget spent on random tokens does not.
"""

import torch

from toolkit import (
    clone_cache,
    greedy,
    key_deviation,
    layer_kv,
    num_layers,
    set_layer_kv,
)

CHECK_LAYER = 1  # early layer used for the deviation ranking


def patch_tokens(pos_cache, joint_cache, token_idx):
    """Return a clone of ``pos_cache`` where the K/V of ``token_idx`` (in
    every layer) are replaced by the corresponding entries of
    ``joint_cache``."""
    patched = clone_cache(pos_cache)
    idx = torch.as_tensor(sorted(int(i) for i in token_idx), dtype=torch.long)
    for layer in range(num_layers(patched)):
        k, v = layer_kv(patched, layer)
        jk, jv = layer_kv(joint_cache, layer)
        k[:, :, idx, :] = jk[:, :, idx, :]
        v[:, :, idx, :] = jv[:, :, idx, :]
        set_layer_kv(patched, layer, k, v)
    return patched


def sweep(model, tok, sc, pos_cache, joint_cache,
          ratios=(0.05, 0.10, 0.15, 0.25, 0.50),
          seeds=(0, 1, 2), max_new=16):
    """Budget sweep: deviation-ranked selection vs random selection."""
    T = sc.context_len
    dev = key_deviation(pos_cache, joint_cache, CHECK_LAYER, 0, T)
    ranking = torch.argsort(dev, descending=True)

    rows = []
    for r in ratios:
        k = max(1, int(round(T * r)))

        chosen = ranking[:k].tolist()
        ans_dev = greedy(
            model, tok, patch_tokens(pos_cache, joint_cache, chosen),
            sc.question, max_new=max_new,
        )

        rand_answers = []
        for s in seeds:
            g = torch.Generator().manual_seed(s)
            rand_idx = torch.randperm(T, generator=g)[:k].tolist()
            rand_answers.append(
                greedy(
                    model, tok, patch_tokens(pos_cache, joint_cache, rand_idx),
                    sc.question, max_new=max_new,
                )
            )
        rows.append((r, k, ans_dev, rand_answers))
    return rows, dev


def main(model, tok, sc, pos_cache, joint_cache, expected, max_new=16):
    rows, dev = sweep(model, tok, sc, pos_cache, joint_cache, max_new=max_new)
    T = sc.context_len
    print(f"\n=== Run 5: selective recomputation over {T} context tokens ===")
    print(f"(token ranking by key deviation at layer {CHECK_LAYER})")
    header = f"  {'budget':>7} {'tokens':>7}  {'deviation-ranked':<34} random"
    print(header)
    for r, k, ans_dev, rand_answers in rows:
        ok = "OK " if expected.lower() in ans_dev.lower() else "   "
        rand_ok = sum(expected.lower() in a.lower() for a in rand_answers)
        print(
            f"  {r:>6.0%} {k:>7}  {ok}{ans_dev[:30]!r:<31} "
            f"{rand_ok}/{len(rand_answers)} correct"
        )
    print(
        "\nExpected on a trained model: the deviation-ranked answer flips to "
        "the correct one at a small budget (~10%) and stays correct, while "
        "random selection fails even at 50%. It is not how much you "
        "recompute that matters - it is which tokens."
    )
    return rows
