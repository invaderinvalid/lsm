import json
import time
from pathlib import Path


def log_jsonl(path: Path, record: dict) -> None:
    record = {"ts": time.time(), **record}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")
