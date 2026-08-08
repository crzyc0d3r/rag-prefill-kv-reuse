"""Production-grade non-prefix KV reuse: CacheBlend via LMCache on vLLM.

The from-scratch experiments in this repo hand-verify the *selection rule*
(fix the tokens whose reused keys deviate most, measured at an early
layer). CacheBlend implements the same rule with none of the notebook
shortcuts: it reuses stored chunk caches as they are, re-rotates their keys
to correct positions, and runs a genuine partial forward pass over the
high-deviation subset against the assembled cache.

Requirements (deliberately not in requirements.txt):
  * a CUDA GPU with ~24 GB memory for a 7B model
  * pip install vllm lmcache
  * see https://github.com/LMCache/LMCache for current setup notes

This script is a reference configuration, guarded so importing the repo
never requires GPU packages.
"""

import os

# CacheBlend knobs - these two numbers are exactly what the from-scratch
# sweep in selective_recompute.py measures:
#  * the check layer (deviation is legible at an early layer)
#  * the recompute budget (the sweep needs ~10%; 15% adds margin for
#    real traffic)
os.environ.setdefault("LMCACHE_ENABLE_BLENDING", "True")
os.environ.setdefault("LMCACHE_BLEND_SPECIAL_STR", " # # ")
os.environ.setdefault("LMCACHE_BLEND_CHECK_LAYERS", "1")
os.environ.setdefault("LMCACHE_BLEND_RECOMPUTE_RATIOS", "0.15")
os.environ.setdefault("LMCACHE_CHUNK_SIZE", "256")
os.environ.setdefault("LMCACHE_LOCAL_CPU", "True")
os.environ.setdefault("LMCACHE_MAX_LOCAL_CPU_SIZE", "5")

MODEL = os.environ.get("BLEND_MODEL", "mistralai/Mistral-7B-Instruct-v0.2")

from scenario import CHUNK1, CHUNK2, CHUNK3, PREFIX, QUESTION  # noqa: E402


def main():
    try:
        from lmcache.integration.vllm.utils import ENGINE_NAME  # noqa: F401
        from vllm import LLM, SamplingParams
        from vllm.config import KVTransferConfig
    except ImportError as e:
        raise SystemExit(
            f"GPU stack not installed ({e}). This demo needs a CUDA GPU with "
            "vllm + lmcache; run the CPU experiments via main.py instead."
        )

    ktc = KVTransferConfig(
        kv_connector="LMCacheConnectorV1",
        kv_role="kv_both",
    )
    llm = LLM(
        model=MODEL,
        kv_transfer_config=ktc,
        max_model_len=8000,
        gpu_memory_utilization=0.8,
        enable_prefix_caching=False,
    )

    blend_sep = os.environ["LMCACHE_BLEND_SPECIAL_STR"]

    # The chunks are deliberately NOT a shared prefix: a distractor sits
    # between the two documents that must be bridged. Handing each chunk
    # separated by the blend marker lets LMCache locate and blend the
    # per-chunk caches, recomputing only the high-deviation subset.
    prompt = blend_sep.join([PREFIX, CHUNK1, CHUNK2, CHUNK3, QUESTION])

    out = llm.generate(
        [prompt], SamplingParams(temperature=0.0, max_tokens=24)
    )
    for o in out:
        print(o.outputs[0].text.strip())


if __name__ == "__main__":
    main()
