"""Download enwik8 + one shard of Hindi Wikipedia and write raw-byte splits.

    python scripts/prepare_data.py            # writes data/{en,hi}_{train,val,test}.bin

Splits: 90% / 5% / 5% of 100 MB per language. Needs: pyarrow.
"""

import io
import urllib.request
import zipfile
from pathlib import Path

import pyarrow.parquet as pq

ENWIK8 = "http://mattmahoney.net/dc/enwik8.zip"
HINDI = ("https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/"
         "20231101.hi/train-00001-of-00002.parquet")
OUT = Path("data")


def split(lang: str, data: bytes) -> None:
    n = min(len(data), 100_000_000)
    a, b = int(n * 0.9), int(n * 0.95)
    for name, part in (("train", data[:a]), ("val", data[a:b]), ("test", data[b:n])):
        (OUT / f"{lang}_{name}.bin").write_bytes(part)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    raw = urllib.request.urlopen(ENWIK8).read()
    split("en", zipfile.ZipFile(io.BytesIO(raw)).read("enwik8"))
    raw = urllib.request.urlopen(HINDI).read()
    texts = pq.read_table(io.BytesIO(raw), columns=["text"]).column("text").to_pylist()
    split("hi", "\n\n".join(texts).encode("utf-8"))
    print("wrote", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
