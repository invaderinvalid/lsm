"""Entrypoint: train + eval one E1 variant end to end.

    python experiments/e1_structure_former/run_e1.py --variant soft_boundary
"""

import argparse
from lsm.training import train, eval as eval_mod


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True,
                         choices=["fixed_patch", "entropy_patch", "soft_boundary", "recursive_merge"])
    parser.add_argument("--config", default="configs/e1_structure_former.yaml")
    args = parser.parse_args()

    train.main(args.variant, args.config)
    eval_mod.main(args.variant, checkpoint_path=f"runs/e1/{args.variant}/checkpoint.pt")


if __name__ == "__main__":
    main()
