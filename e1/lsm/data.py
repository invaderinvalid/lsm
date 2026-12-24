"""Raw byte-stream data for E1: English (enwik8) + Hindi (Wikipedia), no tokenizer.

Files are produced by scripts/prepare_data.py:
    data/{en,hi}_{train,val,test}.bin   raw UTF-8 bytes
"""

from pathlib import Path

import numpy as np
import torch

LANGS = ("en", "hi")


class ByteStream:
    def __init__(self, data_dir: str | Path, split: str, langs=LANGS):
        self.data = {
            lang: np.memmap(Path(data_dir) / f"{lang}_{split}.bin", dtype=np.uint8, mode="r")
            for lang in langs
        }
        self.langs = list(langs)

    def random_batch(self, batch_size: int, seq_len: int, rng: np.random.Generator) -> torch.Tensor:
        """Half the rows from each language (rows alternate languages).

        Returns [batch, seq_len + 1] int64: inputs are [:, :-1], targets [:, 1:].
        """
        rows = []
        for i in range(batch_size):
            arr = self.data[self.langs[i % len(self.langs)]]
            start = int(rng.integers(0, len(arr) - seq_len - 1))
            rows.append(np.asarray(arr[start : start + seq_len + 1]))
        return torch.from_numpy(np.stack(rows).astype(np.int64))

    def fixed_batches(self, lang: str, batch_size: int, seq_len: int, n_batches: int):
        """Deterministic, non-overlapping, evenly spaced windows (identical for every variant)."""
        arr = self.data[lang]
        total = n_batches * batch_size
        stride = (len(arr) - seq_len - 1) // total
        starts = [i * stride for i in range(total)]
        for b in range(n_batches):
            chunk = starts[b * batch_size : (b + 1) * batch_size]
            rows = np.stack([np.asarray(arr[s : s + seq_len + 1]) for s in chunk])
            yield torch.from_numpy(rows.astype(np.int64))
