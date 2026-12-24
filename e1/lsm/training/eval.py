"""Held-out and unseen-combination evaluation for a trained E1 variant.
Produces the numbers gate_check.py reads to decide E1 -> E2 promotion."""

import argparse


def main(variant_name: str, checkpoint_path: str) -> None:
    # TODO: run eval_step over held-out set (bits_per_byte),
    # unseen-combination set (compositional_generalization_ratio),
    # perturbed-input set (boundary_stability),
    # and per-language sets (language_parity). Write runs/e1/<variant>/eval.json
    raise NotImplementedError


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    main(args.variant, args.checkpoint)
