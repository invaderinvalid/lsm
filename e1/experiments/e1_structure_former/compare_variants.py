"""Aggregate runs/e1/*/eval.json across all four variants (+ E0 baseline)
into a single comparison table, one row per variant, one column per metric
in configs/e1_structure_former.yaml `metrics:`.
"""

import json
from pathlib import Path


def main(runs_dir: str = "runs/e1") -> None:
    rows = []
    for variant_dir in sorted(Path(runs_dir).iterdir()):
        eval_path = variant_dir / "eval.json"
        if eval_path.exists():
            rows.append({"variant": variant_dir.name, **json.loads(eval_path.read_text())})
    # TODO: pretty-print / write comparison_table.csv
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
