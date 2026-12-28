import math
import random
import shutil
from collections.abc import Collection, Generator
from contextlib import ExitStack, contextmanager
from pathlib import Path

import polars as pl
from tqdm import tqdm

from zeitenwende_sgns.config import CORPUS_DIR, PREPROCESSED_DIR, SOURCE_GROUPS, Period
from zeitenwende_sgns.util import source_period_parser

DEFAULT_EXCLUDE_UPOS = frozenset({"PUNCT", "SYM", "SPACE"})

# Add to `exclude_upos` for a corpus without stopwords
FUNCTION_WORD_UPOS = frozenset({"ADP", "AUX", "CCONJ", "DET", "PART", "PRON", "SCONJ"})

YEAR = r"^(1[89]|20)\d\d$"
NUMBER = r"^\d+([.,]\d+)*\.?$"

SHUFFLE_BUCKET_BYTES = 512 * 2**20


@contextmanager
def replace_dir(output_dir: Path) -> Generator[Path]:
    """Yield a temporary directory that replaces `output_dir` once the block
    finishes without error, so a crashed run leaves no half-written output"""
    tmp_dir = output_dir.with_name(output_dir.name + ".tmp")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)
    yield tmp_dir
    if output_dir.exists():
        shutil.rmtree(output_dir)
    tmp_dir.rename(output_dir)


def period_label(period: Period) -> pl.Expr:
    """Time slice label from the `date` column, e.g. 2022, 2022-H1 or 2022-Q1"""
    date = pl.col("date")
    year = date.dt.year().cast(pl.String)
    if period == "year":
        return year
    if period == "half":
        return pl.concat_str(year, pl.lit("-H"), (date.dt.month() - 1) // 6 + 1)
    if period == "quarter":
        return pl.concat_str(year, pl.lit("-Q"), date.dt.quarter())
    raise ValueError(f"Unknown period: {period}")


def mask_numbers(lemma: pl.Expr) -> pl.Expr:
    """Replace lemmas that look like years (1800-2099) with <year> and other
    numbers (e.g. 3, 3,5, 1.000 or the ordinal 1.) with <num>"""
    return (
        pl.when(lemma.str.contains(YEAR))
        .then(pl.lit("<year>"))
        .when(lemma.str.contains(NUMBER))
        .then(pl.lit("<num>"))
        .otherwise(lemma)
    )


def shard_sentences(
    path: Path,
    period: Period,
    years: range | None,
    exclude_upos: Collection[str],
    min_tokens: int,
    keep_numbers: bool,
) -> pl.DataFrame:
    """One row per sentence with its time slice label and its lemmas joined by
    spaces, leaving out tokens with an excluded UPOS tag and documents outside
    `years` (if given). Unless `keep_numbers` is set, numbers are replaced by
    placeholders (see `mask_numbers`)."""
    token = pl.element()
    lemma = token.filter(
        ~token.struct.field("upos").is_in(list(exclude_upos))
    ).struct.field("lemma")
    documents = pl.read_parquet(path, columns=["date", "text_preprocessed"])
    if years is not None:
        documents = documents.filter(pl.col("date").dt.year().is_in(list(years)))
    return (
        documents.drop_nulls("text_preprocessed")
        .select(
            period_label(period).alias("label"),
            pl.col("text_preprocessed").alias("sentence"),
        )
        .explode("sentence")
        .with_columns(
            pl.col("sentence").list.eval(lemma if keep_numbers else mask_numbers(lemma))
        )
        .filter(pl.col("sentence").list.len() >= min_tokens)
        .with_columns(pl.col("sentence").list.join(" "))
    )


def shuffle_lines(path: Path, seed: int = 1) -> None:
    """Shuffle the lines of `path` in place. Files larger than
    `SHUFFLE_BUCKET_BYTES` are dealt at random into temporary buckets of about that
    size first, which are shuffled one at a time, so memory use stays bounded."""
    rng = random.Random(f"{seed}-{path.name}")
    n_buckets = max(1, math.ceil(path.stat().st_size / SHUFFLE_BUCKET_BYTES))
    bucket_paths = [path.with_name(f"{path.name}.{i}") for i in range(n_buckets)]
    with ExitStack() as stack, open(path, "rb") as lines:
        buckets = [stack.enter_context(open(p, "wb")) for p in bucket_paths]
        for line in lines:
            buckets[rng.randrange(n_buckets)].write(line)
    with open(path, "wb") as out:
        for bucket_path in bucket_paths:
            bucket = bucket_path.read_bytes().splitlines(keepends=True)
            rng.shuffle(bucket)
            out.writelines(bucket)
            bucket_path.unlink()


def split(
    input_dirs: Path | Collection[Path],
    output_dir: Path,
    period: Period = "year",
    years: range | None = None,
    shuffle: bool = False,
    exclude_upos: Collection[str] = DEFAULT_EXCLUDE_UPOS,
    min_tokens: int = 2,
    keep_numbers: bool = False,
) -> dict[str, Path]:
    """Split the preprocessed shards in `input_dirs` (one directory per source) into
    time slices and write one gensim `corpus_file` per slice to `output_dir` (one
    sentence of lemmas per line). Several sources are combined into one corpus.
    Only documents from `years` are kept if given. Sentences are in shard order
    unless `shuffle` is set, which matters for a corpus of several sources, since
    each training worker reads one contiguous part of the file. Numbers are masked
    unless `keep_numbers` is set. An existing `output_dir` is replaced. Returns the
    files by label."""
    if isinstance(input_dirs, Path):
        input_dirs = [input_dirs]
    paths = [path for d in input_dirs for path in sorted(d.glob("*.parquet"))]
    with replace_dir(output_dir) as tmp_dir:
        with ExitStack() as stack:
            files = {}
            for path in tqdm(paths, unit="shard"):
                sentences = shard_sentences(
                    path, period, years, exclude_upos, min_tokens, keep_numbers
                )
                for (label,), group in sentences.partition_by(
                    "label", as_dict=True, maintain_order=True
                ).items():
                    if label not in files:
                        files[label] = stack.enter_context(
                            open(tmp_dir / f"{label}.txt", "w", encoding="utf-8")
                        )
                    files[label].write("\n".join(group["sentence"]) + "\n")
        if shuffle:
            for label in tqdm(sorted(files), unit="file", desc="Shuffling"):
                shuffle_lines(tmp_dir / f"{label}.txt")

    return {label: output_dir / f"{label}.txt" for label in sorted(files)}


if __name__ == "__main__":
    parser = source_period_parser(
        "Split the preprocessed data of a source or source group into time slices"
    )
    parser.add_argument(
        "--shuffle", action="store_true", help="shuffle the sentences of each slice"
    )
    args = parser.parse_args()

    if args.source in SOURCE_GROUPS:
        group = SOURCE_GROUPS[args.source]
        input_dirs = [PREPROCESSED_DIR / source for source in group.sources]
        years = group.years
    else:
        input_dirs, years = [PREPROCESSED_DIR / args.source], None
    missing = [str(d) for d in input_dirs if not d.is_dir()]
    if missing:
        parser.error(f"No preprocessed data in {', '.join(missing)}")

    split(
        input_dirs,
        CORPUS_DIR / args.source / args.period,
        period=args.period,
        years=years,
        shuffle=args.shuffle,
    )
