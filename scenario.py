"""The multi-hop test scenario.

Three retrieved chunks and a question whose answer lives in no single chunk.
The entities are invented on purpose: the model cannot lean on a memorised
fact, so the answer must be assembled from two different chunks at inference
time.

Answering takes two hops:

* Zorbex is in Mirelle        (chunk 1)
* Mirelle is in Kaltania      (chunk 3)

Chunk 2 is an unrelated distractor sitting between them.
The correct answer is **Kaltania**.
"""

import torch

PREFIX = (
    "You are a careful assistant. Use only the documents below to answer "
    "the question at the end.\n\n"
)

CHUNK1 = (
    "Document A: The city of Zorbex lies in the province of Mirelle. "
    "Its riverside markets are known for glassware and salt.\n\n"
)

CHUNK2 = (
    "Document B: The river Quenna floods every spring, carrying silt down "
    "to the lowland farms and filling the canal basins.\n\n"
)

CHUNK3 = (
    "Document C: The province of Mirelle belongs to the nation of Kaltania, "
    "which is governed from the capital Veyruna.\n\n"
)

QUESTION = (
    "Question: In which nation is the city of Zorbex located? "
    "Answer with just the nation's name.\nAnswer:"
)

EXPECTED = "Kaltania"
ONE_HOP_TRAP = "Mirelle"


def enc(tok, text):
    """Tokenise without special tokens.

    Suppressing special tokens matters because the chunks are concatenated
    manually: an auto-inserted BOS at the start of every chunk would inject
    tokens that do not exist in the joint sequence and shift every
    downstream position.
    """
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids
    return ids.to(torch.long)


def build(tok):
    """Encode all segments and compute their true absolute offsets.

    With the prefix occupying positions ``[0, lp)``, chunk one begins at
    ``lp``, chunk two at ``lp + l1``, and chunk three at ``lp + l1 + l2``.
    These offsets are the ground truth for position: passing them as
    ``start_pos`` produces a positionally correct cache; passing zero
    instead produces the naive one.
    """
    p = enc(tok, PREFIX)
    c1 = enc(tok, CHUNK1)
    c2 = enc(tok, CHUNK2)
    c3 = enc(tok, CHUNK3)
    q = enc(tok, QUESTION)

    lp, l1, l2, l3 = (x.shape[1] for x in (p, c1, c2, c3))
    offsets = {
        "prefix": 0,
        "c1": lp,
        "c2": lp + l1,
        "c3": lp + l1 + l2,
        "question": lp + l1 + l2 + l3,
    }
    return SimpleScenario(p, c1, c2, c3, q, offsets)


class SimpleScenario:
    def __init__(self, p, c1, c2, c3, q, offsets):
        self.prefix = p
        self.chunks = [c1, c2, c3]
        self.question = q
        self.offsets = offsets

    @property
    def segments(self):
        """(ids, true_offset) for prefix + each chunk, in order."""
        keys = ["prefix", "c1", "c2", "c3"]
        seqs = [self.prefix] + self.chunks
        return [(ids, self.offsets[k]) for ids, k in zip(seqs, keys)]

    @property
    def joint_ids(self):
        return torch.cat([self.prefix] + self.chunks, dim=1)

    @property
    def context_len(self):
        return self.offsets["question"]

    def chunk_span(self, idx):
        """Token range [t0, t1) of chunk ``idx`` (0-based) in the joint context."""
        keys = ["c1", "c2", "c3", "question"]
        t0 = self.offsets[keys[idx]]
        t1 = self.offsets[keys[idx + 1]] if idx + 1 < len(keys) else self.context_len
        return t0, t1
