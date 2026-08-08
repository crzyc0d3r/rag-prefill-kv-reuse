"""Entry point: run the prefill / KV-reuse experiments.

Usage
-----
Full study on the real model (downloads ~1 GB once, runs on CPU):

    python main.py

Offline smoke test (tiny random-weights model, no downloads; validates the
machinery, not the answers - and note the sinks stage will show the null
result, since sinks are learned during training):

    python main.py --smoke

Individual stages:

    python main.py --stage answers      # runs 1-4
    python main.py --stage selective    # run 5 (deviation-guided repair)
    python main.py --stage divergence   # layer-wise key divergence figure
    python main.py --stage sinks        # attention-sink measurement figure
"""

import argparse

import attention_sinks
import key_divergence
import run_experiments
import scenario as scn
import selective_recompute
from toolkit import DEFAULT_MODEL, load_model


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    help=f"HF model id (default: {DEFAULT_MODEL})")
    ap.add_argument("--smoke", action="store_true",
                    help="tiny random-weights model, fully offline")
    ap.add_argument("--stage", default="all",
                    choices=["all", "answers", "selective", "divergence", "sinks"])
    ap.add_argument("--max-new", type=int, default=16,
                    help="max tokens to greedy-decode per answer")
    args = ap.parse_args()

    tok, model = load_model(args.model, smoke=args.smoke)
    sc = scn.build(tok)
    print(
        f"model: {'smoke (random init)' if args.smoke else args.model} | "
        f"context tokens: {sc.context_len} | "
        f"question tokens: {sc.question.shape[1]}"
    )

    joint = run_experiments.build_joint(model, sc)

    if args.stage in ("all", "answers"):
        run_experiments.main(model, tok, sc, max_new=args.max_new)

    if args.stage in ("all", "selective", "divergence"):
        pos = run_experiments.build_pos(model, sc)
        if args.stage in ("all", "selective"):
            selective_recompute.main(
                model, tok, sc, pos, joint, scn.EXPECTED, max_new=args.max_new
            )
        if args.stage in ("all", "divergence"):
            key_divergence.main(sc, pos, joint)

    if args.stage in ("all", "sinks"):
        naive = run_experiments.build_naive(model, sc)
        attention_sinks.main(model, sc, joint, naive)


if __name__ == "__main__":
    main()
