r"""Build and plot 20,000 qrels positives and 20,000 model-graded negatives.

Run from the project root:
    .\.venv\Scripts\python.exe -u src\lex_sem_plot.py --show

Default dataset: output/msmarco-20-20-plot-pairs.json
Default figure:  output/msmarco-20-20-plot-pairs.png

Sample positives uniformly from qrels pairs found in the full candidate pool.
Exclude every known qrels positive from the grade-0/1 negative population.
Original scores are retained; positive relevance_score is set to 3.
A valid balanced dataset is reused without rescanning the source files.
The first build streams the large candidate JSON once. No OpenAI calls,
embedding generation, or index updates are performed.
"""

import argparse
from collections import Counter
import json
import logging
import math
from pathlib import Path
import random
import time


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QRELS = PROJECT_ROOT / "msmarco-dataset" / "qrels.dev.tsv"
DEFAULT_CANDIDATES = PROJECT_ROOT / "output" / "dev-flat-k1000.json"
DEFAULT_GRADED = PROJECT_ROOT / "output" / "msmarco-relevance-graded.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "output" / "msmarco-20-20-plot-pairs.json"
SCORE_FIELDS = {"query_id", "passage_id", "lexical_score", "semantic_score"}
GRADED_FIELDS = SCORE_FIELDS | {"relevance_score"}
X_TICKS = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
Y_TICKS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
LOGGER = logging.getLogger(__name__)


def _pair_key(row):
    return row["query_id"], row["passage_id"]


def _validate_record(row, fields, location):
    if not isinstance(row, dict) or row.keys() != fields:
        raise ValueError(f"Expected exactly {sorted(fields)} at {location}.")
    for field in ("query_id", "passage_id"):
        value = row[field]
        if not isinstance(value, str) or not value.isascii() or not value.isdigit():
            raise ValueError(f"Invalid {field} at {location}: {value!r}.")
    for field in ("lexical_score", "semantic_score"):
        value = row[field]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"Invalid {field} at {location}: {value!r}.")
    if "relevance_score" in fields:
        grade = row["relevance_score"]
        if type(grade) is not int or grade not in (0, 1, 2, 3):
            raise ValueError(f"Invalid relevance_score at {location}: {grade!r}.")


def iter_records(path, fields):
    """Read the project's JSON array one object per line, without loading it all."""
    decoder = json.JSONDecoder()
    opened = closed = have_rows = comma = False
    with Path(path).open("r", encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, start=1):
            text = line.strip()
            if not text:
                continue
            if closed:
                raise ValueError(f"Content after the JSON array in {path} at line {line_number}.")
            if not opened:
                if text not in ("[", "[]"):
                    raise ValueError(f"Expected a JSON array with one object per line in {path}.")
                opened, closed = True, text == "[]"
                continue
            if text == "]":
                if have_rows and comma:
                    raise ValueError(f"Trailing comma in {path} before line {line_number}.")
                closed = True
                continue
            if have_rows and not comma:
                raise ValueError(f"Missing comma in {path} before line {line_number}.")
            row, end = decoder.raw_decode(text)
            suffix = text[end:].strip()
            if suffix not in ("", ","):
                raise ValueError(f"Expected one object per line in {path} at line {line_number}.")
            _validate_record(row, fields, f"{path}, line {line_number}")
            have_rows, comma = True, suffix == ","
            yield row
    if not opened or not closed:
        raise ValueError(f"Incomplete JSON array in {path}.")


def read_positive_qrels(path):
    """Return unique positive pair keys in qrels order; columns are 1 and 3."""
    pairs = {}
    with Path(path).open("r", encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, start=1):
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) != 4:
                raise ValueError(f"Expected four qrels columns at line {line_number}.")
            query_id, _, passage_id, relevance = fields
            if any(not value.isascii() or not value.isdigit() for value in (query_id, passage_id)):
                raise ValueError(f"Invalid qrels IDs at line {line_number}.")
            if relevance != "1":
                raise ValueError(f"Expected positive qrels label 1 at line {line_number}.")
            pairs[(query_id, passage_id)] = None
    return list(pairs)


def collect_negatives(path, positive_keys):
    """Keep grade 0/1 pairs after excluding ALL known qrels positives."""
    negatives, seen = [], set()
    negative_count = excluded = 0
    for row in iter_records(path, GRADED_FIELDS):
        key = _pair_key(row)
        if key in seen:
            raise ValueError(f"Repeated graded query-passage pair: {key}.")
        seen.add(key)
        if row["relevance_score"] not in (0, 1):
            continue
        negative_count += 1
        if key in positive_keys:
            excluded += 1
            continue
        negatives.append(row)
    LOGGER.info("Negative pool: %s grades 0/1; %s known qrels positives found and excluded; %s eligible",
                f"{negative_count:,}", f"{excluded:,}", f"{len(negatives):,}")
    return negatives, negative_count, excluded


def lookup_positive_scores(path, positive_keys, *, log_every=5_000_000):
    """Scan the full candidate pool once and retain only qrels-positive matches."""
    matches = {}
    started = time.monotonic()
    for scanned, row in enumerate(iter_records(path, SCORE_FIELDS), start=1):
        key = _pair_key(row)
        if key in positive_keys:
            if key in matches:
                raise ValueError(f"Repeated positive query-passage pair in candidate pool: {key}.")
            matches[key] = row
        if scanned % log_every == 0:
            LOGGER.info("Scanned %s candidate pairs; matched %s qrels positives | %.1f min",
                        f"{scanned:,}", f"{len(matches):,}", (time.monotonic() - started) / 60)
    return matches


def validate_dataset(rows, pairs_per_class=20_000):
    expected = 2 * pairs_per_class
    if len(rows) != expected:
        raise ValueError(f"Expected {expected:,} plot pairs; found {len(rows):,}.")
    seen, counts = set(), Counter()
    for index, row in enumerate(rows):
        _validate_record(row, GRADED_FIELDS, f"plot row {index}")
        for field in ("lexical_score", "semantic_score"):
            if not 0.0 <= row[field] <= 1.0:
                raise ValueError(f"{field} for pair {_pair_key(row)} is outside the requested plot range [0, 1]; scores are not clipped.")
        key = _pair_key(row)
        if key in seen:
            raise ValueError(f"Repeated query-passage pair in plot dataset: {key}.")
        seen.add(key)
        grade = row["relevance_score"]
        if grade == 2:
            raise ValueError("The plot dataset must contain only grade-3 positives and grade-0/1 negatives.")
        counts["positive" if grade == 3 else "negative"] += 1
    if counts["positive"] != pairs_per_class or counts["negative"] != pairs_per_class:
        raise ValueError(f"Expected {pairs_per_class:,} positives and {pairs_per_class:,} negatives; found {dict(counts)}.")


def load_cached_dataset(path, pairs_per_class=20_000):
    # The known-size cache is small enough to load, including if an editor
    # reformats it. Guard against accidentally loading a multi-GB source pool.
    path = Path(path)
    maximum_bytes = max(1024 * 1024, 2 * pairs_per_class * 2048)
    if path.stat().st_size > maximum_bytes:
        raise ValueError("The cached plot file is unexpectedly large for the requested pair count.")
    with path.open("r", encoding="utf-8-sig") as source:
        rows = json.load(source)
    if not isinstance(rows, list):
        raise ValueError("The cached plot dataset must be a JSON array.")
    validate_dataset(rows, pairs_per_class)
    return rows


def _write_dataset(path, rows, *, replace=False):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    if temporary.exists() or (path.exists() and not replace):
        raise FileExistsError(f"Output or temporary output already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with temporary.open("x", encoding="utf-8", newline="\n") as destination:
        destination.write("[\n")
        for index, row in enumerate(rows):
            if index:
                destination.write(",\n")
            destination.write(json.dumps(row, allow_nan=False))
        destination.write("\n]\n")
    if not replace and path.exists():
        raise FileExistsError(f"Output appeared during writing: {path}")
    if replace:
        temporary.replace(path)
    else:
        temporary.rename(path)


def build_plot_dataset(qrels_path=DEFAULT_QRELS, candidates_path=DEFAULT_CANDIDATES,
                       graded_path=DEFAULT_GRADED, output_path=DEFAULT_OUTPUT, *,
                       pairs_per_class=20_000, seed=42, rebuild=False, log_every=5_000_000):
    """Reuse a valid balanced cache, or build it without changing the input data."""
    if pairs_per_class < 1 or log_every < 1:
        raise ValueError("pairs_per_class and log_every must be positive.")
    qrels_path, candidates_path, graded_path, output_path = (
        Path(path).expanduser().resolve() for path in (qrels_path, candidates_path, graded_path, output_path))
    temporary = output_path.with_name(output_path.name + ".tmp")
    if len({qrels_path, candidates_path, graded_path, output_path, temporary}) != 5:
        raise ValueError("Source, output, and temporary paths must all differ.")
    if output_path.exists() and not rebuild:
        try:
            rows = load_cached_dataset(output_path, pairs_per_class)
        except ValueError as error:
            raise ValueError(f"Existing plot dataset is invalid: {error} Use --rebuild to replace it after successful resampling.") from error
        LOGGER.info("Reusing %s cached pairs from %s; steps 1 and 2 skipped", f"{len(rows):,}", output_path)
        LOGGER.info("Qrels/negative exclusions are not recomputed when reusing the cache.")
        return rows, {"cached": True, "excluded_qrels_negatives": None, "output": str(output_path)}
    if temporary.exists():
        raise FileExistsError(f"Temporary output already exists: {temporary}")
    for path in (qrels_path, candidates_path, graded_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    qrels_order = read_positive_qrels(qrels_path)
    positive_keys = set(qrels_order)
    if len(positive_keys) < pairs_per_class:
        raise ValueError(f"Only {len(positive_keys):,} distinct qrels positives; need {pairs_per_class:,}.")
    # Check negative availability before doing the expensive full-pool scan.
    negatives, negative_count, excluded = collect_negatives(graded_path, positive_keys)
    if len(negatives) < pairs_per_class:
        raise ValueError(f"Only {len(negatives):,} eligible negatives after excluding {excluded:,} known qrels positives; need {pairs_per_class:,}.")
    LOGGER.info("Looking up %s qrels-positive pairs in %s", f"{len(positive_keys):,}", candidates_path)
    matched = lookup_positive_scores(candidates_path, positive_keys, log_every=log_every)
    matched_keys = [key for key in qrels_order if key in matched]
    missing = len(positive_keys) - len(matched_keys)
    LOGGER.info("Qrels positives: %s matched; %s absent from candidate pool and skipped",
                f"{len(matched_keys):,}", f"{missing:,}")
    if len(matched_keys) < pairs_per_class:
        raise ValueError(f"Only {len(matched_keys):,} qrels positives have stored scores; need {pairs_per_class:,}.")
    rng = random.Random(seed)
    selected_positive_keys = rng.sample(matched_keys, pairs_per_class)
    positives = [dict(matched[key], relevance_score=3) for key in selected_positive_keys]
    selected_negatives = rng.sample(negatives, pairs_per_class)
    rows = positives + selected_negatives
    validate_dataset(rows, pairs_per_class)
    _write_dataset(output_path, rows, replace=rebuild)
    LOGGER.info("Saved %s positives + %s negatives to %s; known-positive negatives found/excluded: %s",
                f"{pairs_per_class:,}", f"{pairs_per_class:,}", output_path, f"{excluded:,}")
    return rows, {"cached": False, "qrels_positives": len(positive_keys),
                  "matched_positives": len(matched_keys), "missing_positives": missing,
                  "negative_pool": negative_count, "eligible_negatives": len(negatives),
                  "excluded_qrels_negatives": excluded, "output": str(output_path)}


def make_scatter_plot(rows, *, pairs_per_class=20_000, seed=42):
    """Return a figure with semantic X, lexical Y, and the requested class colors."""
    validate_dataset(rows, pairs_per_class)
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    # Shuffle draw order without changing the saved dataset, so one whole
    # class is not always painted on top of the other at overlapping scores.
    x = [rows[index]["semantic_score"] for index in order]
    y = [rows[index]["lexical_score"] for index in order]
    colors = ["red" if rows[index]["relevance_score"] == 3 else "black" for index in order]
    figure, axis = plt.subplots(figsize=(10, 7))
    axis.scatter(x, y, c=colors, s=6, alpha=0.6, linewidths=0, rasterized=True)
    axis.set_xlabel("Semantic score")
    axis.set_ylabel("Lexical score")
    axis.set_title("MS MARCO lexical and semantic scores")
    axis.set_xticks(X_TICKS, labels=[f"{value:.1f}" for value in X_TICKS])
    axis.set_yticks(Y_TICKS, labels=[f"{value:.1f}" for value in Y_TICKS])
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.0)
    axis.set_axisbelow(True)
    axis.grid(alpha=0.2, linestyle="--")
    axis.legend(handles=[
        Line2D([], [], linestyle="none", marker="o", markerfacecolor="red", markeredgecolor="none",
               label=f"Positive (qrels): {pairs_per_class:,}"),
        Line2D([], [], linestyle="none", marker="o", markerfacecolor="black", markeredgecolor="none",
               label=f"Negative (grades 0/1): {pairs_per_class:,}"),
    ], loc="upper left")
    figure.tight_layout()
    return figure, axis


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--qrels", type=Path, default=DEFAULT_QRELS)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--graded", type=Path, default=DEFAULT_GRADED)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--figure", type=Path, help="Figure destination; default: OUTPUT with a .png extension.")
    parser.add_argument("--pairs-per-class", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=5_000_000, help="Report progress every N full-pool records.")
    parser.add_argument("--rebuild", action="store_true", help="Explicitly rebuild an existing dataset; replace only after successful sampling.")
    parser.add_argument("--show", action="store_true", help="Also display the saved figure in an interactive window.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        figure_path = (args.figure or args.output.with_suffix(".png")).expanduser().resolve()
        protected = {Path(path).expanduser().resolve() for path in (args.qrels, args.candidates, args.graded, args.output)}
        protected.add(args.output.expanduser().resolve().with_name(args.output.name + ".tmp"))
        if figure_path in protected:
            raise ValueError("The figure path must differ from all source and dataset paths.")
        rows, report = build_plot_dataset(args.qrels, args.candidates, args.graded, args.output,
                                         pairs_per_class=args.pairs_per_class, seed=args.seed,
                                         rebuild=args.rebuild, log_every=args.log_every)
        import matplotlib
        if not args.show:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        figure, _ = make_scatter_plot(rows, pairs_per_class=args.pairs_per_class, seed=args.seed)
        try:
            figure_path.parent.mkdir(parents=True, exist_ok=True)
            figure.savefig(figure_path, dpi=200, bbox_inches="tight")
            LOGGER.info("Saved scatter plot to %s", figure_path)
            if args.show:
                plt.show()
        finally:
            plt.close(figure)
        if not report["cached"]:
            LOGGER.info("Final exclusion count: %s known qrels positives removed from the negative pool",
                        f"{report['excluded_qrels_negatives']:,}")
    except (OSError, ValueError, ImportError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
