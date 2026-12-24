"""Applies the pre-registered gate in configs/e1_structure_former.yaml
`gate:` block to the comparison table. Must be run with thresholds already
filled in BEFORE results are read (section 11 stopping rule) — this script
intentionally errors if `generalization_min_delta` is still null, to stop
anyone from post-hoc rationalizing a threshold after seeing the numbers.
"""

import argparse
import yaml


def main(results_dir: str, config_path: str) -> bool:
    with open(config_path) as f:
        config = yaml.safe_load(f)
    gate = config["gate"]
    if gate["generalization_min_delta"] is None:
        raise RuntimeError(
            "generalization_min_delta is not pre-registered. "
            "Set it from baseline-variance measurement before checking the gate."
        )
    # TODO: load comparison table, check parity_metric <= E0 baseline + parity_margin
    # AND generalization_metric delta >= generalization_min_delta.
    # Return True/False -> gates whether E2 may start.
    raise NotImplementedError


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="runs/e1/")
    parser.add_argument("--config", default="configs/e1_structure_former.yaml")
    args = parser.parse_args()
    passed = main(args.results, args.config)
    print("E1 GATE:", "PASS — proceed to E2" if passed else "FAIL — do not start E2")
