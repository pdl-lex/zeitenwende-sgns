import json
import re
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from gensim.models import KeyedVectors
from tqdm import tqdm

from zeitenwende_sgns.config import ALIGNED_DIR, SOURCE_GROUPS, VSV_DIR
from zeitenwende_sgns.neighbors import load_slices
from zeitenwende_sgns.targets import load_targets
from zeitenwende_sgns.util import source_period_parser

HAS_LETTER = re.compile(r"[^\W\d_]")
MASK_TOKENS = {"<year>", "<num>"}
SLICE_LABEL = re.compile(r"(\d{4})(?:-([HQ])([1-4]))?")
MONTHS_PER_PART = {"H": 6, "Q": 3}
SHIFT_POINTS = {"year": "2022", "half": "2022-H1", "quarter": "2022-Q1"}


def time_slice(label: str, index: int) -> dict:
    """The VSV time slice of a slice label such as 2022, 2022-H1 or 2022-Q1"""
    match = SLICE_LABEL.fullmatch(label)
    if match is None:
        raise ValueError(f"Unknown slice label: {label}")
    year, kind, number = match.groups()
    month = 1 if kind is None else (int(number) - 1) * MONTHS_PER_PART[kind] + 1
    entry = {
        "id": label,
        "label": label.replace("-", " "),
        "index": index,
        "year": int(year),
        "start": f"{year}-{month:02d}-01",
    }
    if kind == "Q":
        entry["quarter"] = int(number)
    return entry


def mean_vector(slices: dict[str, KeyedVectors], word: str) -> np.ndarray | None:
    """Unit-length mean of the aligned vectors of `word` over all slices it occurs in"""
    vectors = [wv[word] for wv in slices.values() if word in wv.key_to_index]
    if not vectors:
        return None
    mean = np.mean(vectors, axis=0, dtype=np.float64)
    return mean / np.linalg.norm(mean)


def nearest_neighbors(
    wv: KeyedVectors, words: list[str], k: int, excluded: set[str]
) -> dict[str, list[tuple[str, float]]]:
    """The `k` words most similar to each of `words` by raw cosine, highest first,
    excluding the word itself, `excluded` and tokens without letters. Similarities
    are computed in float64; exact ties are broken by vocabulary row, as the VSV
    schema requires."""
    vectors = wv.vectors.astype(np.float64)
    rows = [wv.key_to_index[word] for word in words]
    sims = vectors @ vectors[rows].T
    allowed = np.array(
        [
            key not in excluded and HAS_LETTER.search(key) is not None
            for key in wv.index_to_key
        ]
    )

    neighbors = {}
    for column, (word, row) in enumerate(zip(words, rows)):
        candidates = np.flatnonzero(allowed & (np.arange(len(allowed)) != row))
        scores = sims[candidates, column]
        top = candidates[np.lexsort((candidates, -scores))[:k]]
        neighbors[word] = [(wv.index_to_key[i], float(sims[i, column])) for i in top]
    return neighbors


def explained_variance(points: np.ndarray, mean: np.ndarray, axes: np.ndarray) -> float:
    """Share of the variance of `points` around `mean` that the `axes` capture"""
    centered = points - mean
    return float(np.sum((centered @ axes.T) ** 2) / np.sum(centered**2))


def export_bundle(
    aligned_dir: Path,
    out_path: Path,
    targets: Iterable[str],
    anchors: dict[str, str] | None = None,
    k: int = 100,
    stopwords: Iterable[str] = (),
    shift_point: str | None = None,
    name: str = "SGNS",
    description: str = "",
    source: str | None = None,
) -> dict:
    """Export the aligned models in `aligned_dir` (as written by `align_slices`) as a
    bundle for the VSV visualization tool (schema in `pdl-lt-vsv/docs/SCHEMA.md`).
    The bundle is a single JSON file without `meta.neighbor_space`; the neighbor
    lists are precomputed instead.

    - One time slice per model and one aggregate cell per target word and slice it
      occurs in. Slices without the word get no cell, which the tool draws as a
      gap. `freq` is the word's corpus count in that slice.
    - Neighbors are ranked by raw cosine in the full aligned space of each slice,
      excluding the word itself, `stopwords`, masked numbers and tokens without
      letters. Neighbors that are `anchors` are grouped under their cluster.
    - 3D coordinates come from a PCA fitted on the aggregate vectors only. Anchors
      and neighbors are projected into it at their mean vector over all slices,
      since the tool has one position per label.

    Targets and anchors that occur in no slice are skipped with a message. Returns
    the bundle as written to `out_path`."""
    slices = load_slices(aligned_dir)
    anchors = anchors or {}
    excluded = MASK_TOKENS | set(stopwords)

    entities = []
    for word in targets:
        if any(word in wv.key_to_index for wv in slices.values()):
            entities.append(word)
        else:
            print(f"Skipping target {word!r}: it occurs in no slice.")

    cells = [
        (word, label, wv[word].astype(np.float64), wv.get_vecattr(word, "count"))
        for word in entities
        for label, wv in slices.items()
        if word in wv.key_to_index
    ]
    if len(cells) < 3:
        raise ValueError("Need at least three target cells to fit a 3D projection")

    neighbors = {word: {} for word in entities}
    for label, wv in tqdm(slices.items(), unit="slice"):
        present = [word for word in entities if word in wv.key_to_index]
        for word, entries in nearest_neighbors(wv, present, k, excluded).items():
            neighbors[word][label] = [
                {
                    "label": neighbor,
                    "score": round(score, 4),
                    "group": anchors.get(neighbor, "KONTEXT"),
                }
                for neighbor, score in entries
            ]

    cell_vectors = np.stack([vector for _, _, vector, _ in cells])
    mean = cell_vectors.mean(axis=0)
    _, _, vt = np.linalg.svd(cell_vectors - mean, full_matrices=False)
    axes = vt[:3]

    def project(vector: np.ndarray) -> list[float]:
        return [round(float(x), 4) for x in (vector - mean) @ axes.T]

    anchor_entries = []
    for label, cluster in anchors.items():
        vector = mean_vector(slices, label)
        if vector is None:
            print(f"Skipping anchor {label!r}: it occurs in no slice.")
            continue
        anchor_entries.append(
            {
                "label": label,
                "cluster": cluster,
                "lemma": label,
                "vector": [round(float(x), 5) for x in vector],
                "coords_3d": project(vector),
            }
        )
    anchor_labels = {entry["label"] for entry in anchor_entries}

    neighbor_labels = sorted(
        {
            entry["label"]
            for by_slice in neighbors.values()
            for entries in by_slice.values()
            for entry in entries
        }
        - anchor_labels
    )
    neighbor_vectors = np.stack(
        [mean_vector(slices, label) for label in neighbor_labels]
    )

    meta = {
        "name": name,
        "description": description,
        "vector_dim": int(cell_vectors.shape[1]),
        "method": "SGNS",
        "projection": (
            "Word2Vec skip-gram with negative sampling, one model per time slice, "
            "aligned by orthogonal Procrustes. 3D: PCA fitted on the target "
            "vectors; anchors and neighbors are projected in at their mean "
            "vector over all time slices."
        ),
        "shift_point": shift_point,
        "explained_variance_ratio_3d": round(
            explained_variance(cell_vectors, mean, axes), 4
        ),
        "explained_variance_ratio_3d_vocab": round(
            explained_variance(neighbor_vectors, mean, axes), 4
        ),
    }
    if source is not None:
        meta["source"] = source

    bundle = {
        "meta": meta,
        "facets_schema": [],
        "entities": [{"id": word, "label": word} for word in entities],
        "time_slices": [time_slice(label, i) for i, label in enumerate(slices)],
        "anchors": anchor_entries,
        "neighbor_coords": [
            {"label": label, "coords_3d": project(vector)}
            for label, vector in zip(neighbor_labels, neighbor_vectors)
        ],
        "records": [],
        "aggregates": [
            {
                "entity_id": word,
                "time_slice_id": label,
                "facets": {},
                "vector": [round(float(x), 5) for x in vector],
                "coords_3d": project(vector),
                "freq": int(freq),
            }
            for word, label, vector, freq in cells
        ],
        "neighbors": neighbors,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf-8")
    return bundle


def main() -> None:
    parser = source_period_parser(
        "Export the aligned models of a source as a VSV bundle"
    )
    parser.add_argument(
        "--targets",
        type=int,
        default=50,
        help="number of target words, most relevant first (0 for all; default 50)",
    )
    parser.add_argument(
        "-k", type=int, default=100, help="neighbors per word and slice (default 100)"
    )
    args = parser.parse_args()

    targets = load_targets()
    if args.targets:
        targets = targets[: args.targets]
    out_path = VSV_DIR / f"{args.source}_{args.period}.json"
    origin = args.source
    if args.source in SOURCE_GROUPS:
        group = SOURCE_GROUPS[args.source]
        origin = (
            f"{len(group.sources)} Zeitungen ({group.years[0]}–{group.years[-1]}): "
            + ", ".join(source.removeprefix("Work_") for source in group.sources)
        )
    bundle = export_bundle(
        ALIGNED_DIR / args.source / args.period,
        out_path,
        targets=targets,
        k=args.k,
        shift_point=SHIFT_POINTS[args.period],
        name=f"{args.source} SGNS ({args.period})",
        description=(
            f"SGNS-Embeddings je Zeitscheibe ({args.period}) aus {origin}, "
            "per Procrustes ausgerichtet."
        ),
    )
    print(
        f"Wrote {len(bundle['entities'])} targets × {len(bundle['time_slices'])} "
        f"slices to {out_path} ({out_path.stat().st_size / 1e6:.0f} MB)"
    )


if __name__ == "__main__":
    main()
