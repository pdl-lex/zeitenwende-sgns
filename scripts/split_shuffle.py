"""Split the preprocessed sources into quarterly corpus files and shuffle the
sentences of each file. Run with `uv run python scripts/split_shuffle.py`."""

import os
import random
from multiprocessing import get_context
from pathlib import Path

from tqdm import tqdm

from zeitenwende_sgns.config import CORPUS_DIR, PREPROCESSED_DIR
from zeitenwende_sgns.split import split

SOURCES = ["cpp_bt"]
PERIOD = "quarter"
SEED = 1
WORKERS = os.cpu_count()


def shuffle_file(path):
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    random.Random(f"{SEED}-{path.name}").shuffle(lines)
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text("".join(lines), encoding="utf-8")
    tmp_path.rename(path)
    return len(lines)


if __name__ == "__main__":
    paths = []
    for source in SOURCES:
        print(f"Splitting {source}")
        files = split(
            PREPROCESSED_DIR / source, CORPUS_DIR / source / PERIOD, period=PERIOD
        )
        paths.extend(files.values())

    with get_context("spawn").Pool(WORKERS) as pool:
        counts = pool.imap(shuffle_file, paths)
        for path, n in tqdm(zip(paths, counts), total=len(paths), unit="file"):
            tqdm.write(f"{Path(*path.parts[-3:])}: {n:,} sentences")
