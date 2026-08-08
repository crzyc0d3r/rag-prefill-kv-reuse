"""Layer-by-layer key divergence: watching the cross-attention loss directly.

Take chunk 3 from the position-corrected (POS) cache and compare its keys,
layer by layer, against the keys the same chunk gets in the full joint
prefill. Positions are already matched, so any remaining difference is pure
cross-attention loss.

Expected shape on a trained model:

* Layer 0: cosine similarity is 1.0 to several decimals. Layer-zero keys
  come straight from token embeddings, which attend to nothing - with
  positions corrected they must match.
* Layer 1 onward: keys are built from hidden states that already passed
  through attention. In the joint prefill those tokens attended to earlier
  chunks; in the isolated prefill they did not. The gap opens with depth.

No positional correction can close this gap, because the missing
information was never computed.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from toolkit import layer_key_similarity


def main(sc, pos_cache, joint_cache, out_dir="figures"):
    t0, t1 = sc.chunk_span(2)  # chunk 3 (0-based index 2)
    sims = layer_key_similarity(pos_cache, joint_cache, t0, t1)

    print("\n=== Layer-wise key similarity (chunk 3: POS vs JOINT) ===")
    for i, s in enumerate(sims):
        bar = "#" * int(max(0.0, s) * 40)
        print(f"  layer {i:>2}  {s:+.4f}  {bar}")

    os.makedirs(out_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(len(sims)), sims, marker="o")
    ax.set_xlabel("layer")
    ax.set_ylabel("mean key cosine similarity")
    ax.set_title("Chunk-3 key similarity: isolated (POS) vs joint prefill")
    ax.axhline(1.0, ls="--", lw=0.8, c="grey")
    fig.tight_layout()
    path = os.path.join(out_dir, "key_divergence.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  figure -> {path}")
    return sims
