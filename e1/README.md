# LSM — H1 / E1: Structure Former Reproduction & Comparison

Implements the first gated phase of the LSM experimental program.

- **Hypothesis under test — H1 (Learned computational units):**
  A model can discover variable-scale computational structures directly from
  raw bytes/Unicode that match or beat strong byte-latent baselines at
  matched compute.
- **Experiment — E1 (Structure former):**
  Compare four structure-forming strategies under identical local mixer,
  LM head, training budget, and data:
  1. `fixed_patch` — fixed-width byte patches (control baseline)
  2. `entropy_patch` — entropy-based dynamic patches (BLT-style)
  3. `soft_boundary` — learned soft boundary probabilities
  4. `recursive_merge` — learned recursive span merging
- **Gate:** E1 must reach parity with the strongest reproduced byte-latent
  baseline (`E0`) on matched active FLOPs, plus a measurable gain on
  unseen-combination tests, before E2 (routing) begins. Thresholds are set
  in `configs/e1_structure_former.yaml` and must be pre-registered before
  reading results (see `experiments/e1_structure_former/gate_check.py`).

No routing, memory, or control-state modules are included in this phase —
those are gated behind E2–E6 and deliberately out of scope here.

## Layout

```
e1/
├── configs/                     experiment + variant configs (yaml)
├── (data loader: lsm/data.py; files from ../scripts/prepare_data.py)
├── lsm/
│   ├── structure_formers/       the 4 candidate structure-forming modules
│   ├── baselines/               E0 reproduction targets (BLT / H-Net++-like)
│   ├── models/                  local state mixer + LM head + E1 model wrapper
│   ├── metrics/                 bits/byte, FLOPs, boundary stability, SGE, etc.
│   ├── training/                train/eval loops
│   └── utils/                   seeding, logging
├── experiments/e1_structure_former/   entrypoints: run, compare, gate-check
├── tests/                       unit tests for formers + metrics
└── diagrams/                    e1_flow.mermaid — data-flow diagram
```

## Quickstart

```bash
python experiments/e1_structure_former/run_e1.py --variant soft_boundary
python experiments/e1_structure_former/compare_variants.py
python experiments/e1_structure_former/gate_check.py --results runs/e1/
```
