"""CLI-callable training entrypoint for a single E1 variant.
Invoked by experiments/e1_structure_former/run_e1.py.
"""

import argparse
from lsm.training.loop import train_step, eval_step
from lsm.metrics.flops import FlopCounter


def main(variant_name: str, config_path: str) -> None:
    # TODO: load config, build LocalStateMixer + StructureFormer(variant_name) + E1Model,
    # build data loaders per configs/e1_structure_former.yaml `data:` block,
    # loop train_step / eval_step for `compute_budget.train_steps`,
    # log per-step metrics to runs/e1/<variant_name>/metrics.jsonl
    raise NotImplementedError


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True)
    parser.add_argument("--config", default="configs/e1_structure_former.yaml")
    args = parser.parse_args()
    main(args.variant, args.config)
