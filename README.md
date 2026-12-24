# LSM: Learned Structural Model

**Status: archived (December 2026).** This was a research programme for a language model that learns its own units straight from raw bytes, instead of using a tokenizer. I designed it, scaffolded the first experiment and visualised the architecture, then stopped before training anything. I'm publishing it as it is: the plan, the partial code and what I'd do differently.

**[Open the 3D visualisation](viz/index.html)** (run `python3 -m http.server` in `viz/` and open http://localhost:8000)

## The idea

```
raw bytes (no tokenizer)
   ↓
learned variable-scale units
   ↓
relation graph over those units
   ↓
selective memory (some things consolidate, some fade)
   ↓
control state: uncertainty, novelty, conflict, progress
   ↓
sparse computation (depth and experts follow the control state)
   ↓
hypothesis → test → feedback → update
```

No single ingredient is new: BLT and H-Net already learn byte-level units, Titans and Nested Learning cover adaptive memory, MoE and Mixture-of-Depths cover sparse compute. The claim was that *coupling* them could give better structural generalisation at the same compute. The full plan, with its literature audit, metrics, ablations and pre-registered stopping rules, is in [docs/research-plan.md](docs/research-plan.md).

The plan is split into gated experiments (E0 to E6). Each one has to pass before the next one starts.

## What's in this repo

| Path | What it is | State |
|---|---|---|
| `docs/research-plan.md` | The full research programme | Complete |
| `viz/index.html` | Interactive 3D model of the architecture (Three.js, WebXR) | Works. Byte grouping is illustrative, not from a trained model |
| `e1/` | Experiment E1: compare four ways of forming units (fixed patches, entropy patches, learned soft boundaries, recursive merging) at matched compute | Scaffold only. Most modules raise `NotImplementedError` |
| `e1/lsm/data.py`, `e1/lsm/models/blocks.py` | Byte data loader (English + Hindi) and causal transformer block | Written, not yet run |
| `scripts/prepare_data.py` | Downloads enwik8 and a Hindi Wikipedia shard, writes 90/5/5 splits | Works |

## Lessons

- **Check causality first.** The original `LocalStateMixer` uses non-causal convolutions (`padding=2` on both sides), so a next-byte model built on it would see the bytes it is meant to predict. Any patching scheme must decide where a unit starts using only bytes it has already seen.
- **Use the official baselines.** [facebookresearch/blt](https://github.com/facebookresearch/blt) and [goombalab/hnet](https://github.com/goombalab/hnet) already implement entropy patching and learned dynamic chunking. Building on them is cheaper and more convincing than reimplementing them.
- **Scope.** Six gated experiments is a multi-year programme. E1 alone, done properly, is a good project.

## If you want to pick it up

1. `python scripts/prepare_data.py`
2. Implement the four structure formers in `e1/lsm/structure_formers/` behind one shared encoder → patch transformer → byte decoder, with the same average patch size for each.
3. Report held-out bits per byte for English and Hindi, plus active FLOPs per byte.

## License

MIT
