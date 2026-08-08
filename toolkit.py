"""Core KV-cache toolkit: model loading, position-decoupled prefill, cache
splicing, and greedy decoding.

The three primitives here (`prefill`, `cat_caches`, `greedy`) are the entire
instrument set for the experiments. Every experiment in this project is just a
different way of invoking them.

Design notes
------------
`prefill` decouples two things that HF transformers normally couple:

* ``position_ids``   -> the RoPE rotation angle applied to queries/keys
* ``cache_position`` -> the storage slot where new KV entries are written

Writing at slots ``[L, L+S)`` while rotating at ``start_pos`` is exactly what
lets us prefill a chunk "as if" it sat at an arbitrary absolute position,
which is the knob the whole study turns on.
"""

from types import SimpleNamespace

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


# --------------------------------------------------------------------------
# Cache compatibility helpers (transformers >=4.46 and >=5.x layouts)
# --------------------------------------------------------------------------

def layer_kv(cache, i):
    """Return (keys, values) tensors for layer ``i`` of a DynamicCache.

    Shapes are ``[batch, kv_heads, seq, head_dim]``.
    Handles both the ``cache.layers[i].keys`` layout (transformers >= 5)
    and the ``cache.key_cache[i]`` layout (transformers 4.x).
    """
    if hasattr(cache, "layers"):
        return cache.layers[i].keys, cache.layers[i].values
    return cache.key_cache[i], cache.value_cache[i]


def set_layer_kv(cache, i, k, v):
    """Overwrite layer ``i`` of a DynamicCache in place."""
    if hasattr(cache, "layers"):
        cache.layers[i].keys = k
        cache.layers[i].values = v
    else:
        cache.key_cache[i] = k
        cache.value_cache[i] = v


def num_layers(cache):
    if hasattr(cache, "layers"):
        return len(cache.layers)
    return len(cache.key_cache)


def clone_cache(cache):
    """Deep-copy a DynamicCache so decoding cannot contaminate the original.

    Generating from a cache mutates it in place; every experiment reusing a
    cache must therefore decode from a clone.
    """
    out = DynamicCache()
    for i in range(num_layers(cache)):
        k, v = layer_kv(cache, i)
        out.update(k.clone(), v.clone(), i)
    return out


# --------------------------------------------------------------------------
# Model loading
# --------------------------------------------------------------------------

class ByteTokenizer:
    """Minimal offline tokenizer (one byte = one token) for --smoke mode.

    Implements just the slice of the HF tokenizer API this project touches,
    so the full pipeline can be exercised without downloading anything.
    """

    vocab_size = 258
    eos_token_id = 257

    def __call__(self, text, return_tensors="pt", add_special_tokens=False):
        ids = torch.tensor([list(text.encode("utf-8"))], dtype=torch.long)
        return SimpleNamespace(input_ids=ids)

    def decode(self, ids):
        return bytes(int(i) for i in ids if int(i) < 256).decode(
            "utf-8", errors="replace"
        )


def load_model(model_name=DEFAULT_MODEL, smoke=False):
    """Load tokenizer and model in eager-attention fp32 mode.

    fp32: the experiments rank tokens by small numerical key deviations, and
    half-precision rounding noise sits at the same scale as that signal.
    eager attention: the sink measurement asks for ``output_attentions=True``,
    and fused kernels never materialise the full attention matrix.

    ``smoke=True`` builds a tiny randomly initialised model of the same
    architecture family instead of downloading weights. Answers will be
    gibberish (and attention sinks will be absent - they are learned, not
    architectural), but every tensor mechanism runs identically.
    """
    if smoke:
        from transformers import Qwen2Config, Qwen2ForCausalLM

        cfg = Qwen2Config(
            vocab_size=ByteTokenizer.vocab_size,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=4096,
            attn_implementation="eager",
        )
        model = Qwen2ForCausalLM(cfg)
        model = model.to(torch.float32).eval()
        return ByteTokenizer(), model

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.float32,
        attn_implementation="eager",
    )
    model.eval()
    return tok, model


# --------------------------------------------------------------------------
# The three primitives
# --------------------------------------------------------------------------

@torch.no_grad()
def prefill(model, ids, start_pos, past=None, output_attentions=False):
    """Prefill ``ids`` with RoPE positions starting at ``start_pos``.

    Parameters
    ----------
    ids : LongTensor [1, S]
        Token IDs for this segment.
    start_pos : int
        Absolute position given to the first token, i.e. the RoPE rotation
        origin. Pass the segment's true global offset for positionally
        correct caches, or 0 to reproduce the naive isolated prefill.
    past : DynamicCache or None
        If provided, the segment attends to everything already in the cache
        (restoring cross-segment attention) and the cache grows in place.
        If None, the segment attends only to itself.

    Returns
    -------
    (cache, output)
    """
    cache = past if past is not None else DynamicCache()
    L = cache.get_seq_length()
    S = ids.shape[1]
    pos = torch.arange(start_pos, start_pos + S, dtype=torch.long).unsqueeze(0)
    attn = torch.ones(1, L + S, dtype=torch.long)
    out = model(
        input_ids=ids,
        attention_mask=attn,
        position_ids=pos,
        past_key_values=cache,
        use_cache=True,
        cache_position=torch.arange(L, L + S, dtype=torch.long),
        output_attentions=output_attentions,
    )
    return out.past_key_values, out


def cat_caches(caches):
    """Concatenate several independently built caches along the sequence axis.

    This is pure tensor concatenation - no forward pass. That is exactly why
    it is cheap, and exactly why it is wrong: the spliced keys and values
    were computed under assumptions (isolated position zero, no neighbours)
    that the concatenation silently invalidates. The model consumes the
    result without complaint and produces a fluent answer with no signal
    that anything is amiss.
    """
    merged = DynamicCache()
    for i in range(num_layers(caches[0])):
        ks = torch.cat([layer_kv(c, i)[0] for c in caches], dim=2)
        vs = torch.cat([layer_kv(c, i)[1] for c in caches], dim=2)
        merged.update(ks, vs, i)
    return merged


@torch.no_grad()
def greedy(model, tok, cache, first_ids, max_new=24):
    """Greedy-decode an answer on top of ``cache`` without mutating it.

    The question tokens' positions continue from the cache length, so
    rotation angle and storage offset coincide here (no decoupling needed).
    Sampling and temperature are deliberately absent: the output is
    deterministic, so two runs differ only if their caches differ - which
    makes the returned string attributable to the cache alone.
    """
    cache = clone_cache(cache)
    cur = first_ids
    out_ids = []
    for _ in range(max_new):
        L = cache.get_seq_length()
        S = cur.shape[1]
        pos = torch.arange(L, L + S, dtype=torch.long).unsqueeze(0)
        attn = torch.ones(1, L + S, dtype=torch.long)
        o = model(
            input_ids=cur,
            attention_mask=attn,
            position_ids=pos,
            past_key_values=cache,
            use_cache=True,
            cache_position=torch.arange(L, L + S, dtype=torch.long),
        )
        cache = o.past_key_values
        nxt = int(o.logits[0, -1].argmax())
        if tok.eos_token_id is not None and nxt == tok.eos_token_id:
            break
        out_ids.append(nxt)
        cur = torch.tensor([[nxt]], dtype=torch.long)
    return tok.decode(out_ids).strip()


# --------------------------------------------------------------------------
# Measurement helpers
# --------------------------------------------------------------------------

def key_deviation(cache_a, cache_b, layer, t0, t1):
    """Per-token deviation (1 - cosine similarity) between two caches' keys.

    Compares tokens ``[t0, t1)`` at ``layer``. Keys are flattened across
    heads before the cosine, giving one scalar per token position.
    """
    ka, _ = layer_kv(cache_a, layer)
    kb, _ = layer_kv(cache_b, layer)
    a = ka[0, :, t0:t1, :].permute(1, 0, 2).reshape(t1 - t0, -1)
    b = kb[0, :, t0:t1, :].permute(1, 0, 2).reshape(t1 - t0, -1)
    return 1.0 - F.cosine_similarity(a, b, dim=-1)


def layer_key_similarity(cache_a, cache_b, t0, t1):
    """Mean key cosine similarity per layer over token range ``[t0, t1)``."""
    sims = []
    for i in range(num_layers(cache_a)):
        ka, _ = layer_kv(cache_a, i)
        kb, _ = layer_kv(cache_b, i)
        a = ka[0, :, t0:t1, :].permute(1, 0, 2).reshape(t1 - t0, -1)
        b = kb[0, :, t0:t1, :].permute(1, 0, 2).reshape(t1 - t0, -1)
        sims.append(float(F.cosine_similarity(a, b, dim=-1).mean()))
    return sims
