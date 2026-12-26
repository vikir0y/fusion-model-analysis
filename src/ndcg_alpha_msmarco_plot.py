"""Compare six normalizations using mean linear-gain NDCG@1000 versus alpha.

Read the completed raw and six normalized msmarco-15-query JSON files from
output/. Score alpha * semantic + (1 - alpha) * lexical for 21 alpha values.
Save a PNG and a JSON metrics report; add --show for an interactive window.
Inputs are read-only. No retrieval, normalization, or API requests are performed.
"""

import argparse
from dataclasses import dataclass
import hashlib
import json
import logging
import math
import os
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOGGER = logging.getLogger(__name__)
ALPHAS = tuple(index / 20 for index in range(21))
METHODS = (
    "min-max", "theoretical-min-max", "z-score",
    "min-max-lex", "theoretical-min-max-lex", "z-score-lex",
)
STYLES = {
    "min-max": (r"$\phi_{\mathrm{MM}}$", "#0072B2", "-"),
    "theoretical-min-max": (r"$\phi_{\mathrm{TMM}}$", "#E69F00", "-"),
    "z-score": (r"$\phi_{\mathrm{Z}}$", "#009E73", "-"),
    "min-max-lex": (r"$\phi_{\mathrm{MM-LEX}}$", "#D55E00", "--"),
    "theoretical-min-max-lex": (r"$\phi_{\mathrm{TMM-LEX}}$", "#CC79A7", "--"),
    "z-score-lex": (r"$\phi_{\mathrm{Z-LEX}}$", "#8C564B", "--"),
}
FIELDS = {"query_id", "passage_id", "lexical_score", "semantic_score", "relevance_score"}
MAX_POOL_SIZE = 2000
ENDPOINT_TOLERANCE = 1e-12


@dataclass(frozen=True)
class QueryPool:
    passage_ids: tuple
    grades: np.ndarray
    lexical: np.ndarray
    semantic: np.ndarray


def _reject_constant(value):
    raise ValueError(f"Non-finite JSON constant: {value}.")


def _unique_object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate JSON field: {key}.")
        result[key] = value
    return result


def _numeric_id_key(value):
    return int(value), value


def load_graded(path):
    """Load a small completed graded export; accept compact or pretty JSON."""
    path = Path(path).expanduser().resolve()
    before = path.stat()
    encoded = path.read_bytes()
    rows = json.loads(encoded.decode("utf-8-sig"), parse_constant=_reject_constant,
                      object_pairs_hook=_unique_object)
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Expected a nonempty graded JSON array: {path}")
    pools = {}
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or row.keys() != FIELDS:
            raise ValueError(f"Invalid five-field schema at row {index} of {path}.")
        for field in ("query_id", "passage_id"):
            value = row[field]
            if not isinstance(value, str) or not value.isascii() or not value.isdigit():
                raise ValueError(f"Invalid {field} at row {index} of {path}.")
        for field in ("lexical_score", "semantic_score"):
            value = row[field]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"Invalid numeric {field} at row {index} of {path}.")
            try:
                finite = math.isfinite(value) and math.isfinite(float(value))
            except OverflowError:
                finite = False
            if not finite:
                raise ValueError(f"Non-finite {field} at row {index} of {path}.")
        grade = row["relevance_score"]
        if type(grade) is not int or not 0 <= grade <= 3:
            raise ValueError(f"Invalid relevance grade at row {index} of {path}.")
        qid, pid = row["query_id"], row["passage_id"]
        pool = pools.setdefault(qid, {})
        if pid in pool:
            raise ValueError(f"Duplicate query/passage pair ({qid}, {pid}) in {path}.")
        pool[pid] = row
        if len(pool) > MAX_POOL_SIZE:
            raise ValueError(f"Query {qid} exceeds {MAX_POOL_SIZE} candidate pairs.")
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError(f"Input changed during reading: {path}")
    identity = {"path": str(path), "size": after.st_size, "mtime_ns": after.st_mtime_ns,
                "sha256": hashlib.sha256(encoded).hexdigest()}
    return pools, identity


def align_pools(rows, reference=None, *, method="raw"):
    """Align scores on raw passage IDs, giving every exact tie the same order."""
    if reference is not None and rows.keys() != reference.keys():
        missing = sorted(reference.keys() - rows.keys(), key=_numeric_id_key)
        extra = sorted(rows.keys() - reference.keys(), key=_numeric_id_key)
        raise ValueError(f"{method}: query cohort mismatch; missing={missing[:5]}, extra={extra[:5]}.")
    result = {}
    for qid in (reference if reference is not None else rows):
        pool = rows[qid]
        if reference is None:
            ids = tuple(sorted(pool, key=_numeric_id_key))
        else:
            ids = reference[qid].passage_ids
            if set(pool) != set(ids):
                raise ValueError(f"{method}: candidate passage IDs differ from the raw union for query {qid}.")
        grades = np.asarray([pool[pid]["relevance_score"] for pid in ids], dtype=np.float64)
        lexical = np.asarray([pool[pid]["lexical_score"] for pid in ids], dtype=np.float64)
        semantic = np.asarray([pool[pid]["semantic_score"] for pid in ids], dtype=np.float64)
        if reference is not None:
            if not np.array_equal(grades, reference[qid].grades):
                raise ValueError(f"{method}: relevance grades differ from the raw reference for query {qid}.")
            if method.endswith("-lex") and not np.array_equal(semantic, reference[qid].semantic):
                raise ValueError(f"{method}: lexical-only method changed raw semantic scores for query {qid}.")
        result[qid] = QueryPool(ids, grades, lexical, semantic)
    return result


def discount_at(k):
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer.")
    return 1.0 / np.log2(np.arange(2, k + 2, dtype=np.float64))


def ideal_dcg(grades, discount):
    """Linear gain, using the entire judged union to choose the ideal top k."""
    top = np.sort(grades)[::-1][:len(discount)]
    return float(np.dot(top, discount[:len(top)]))


def fused_ranking(pool, alpha, k):
    if alpha == 0.0:
        scores = pool.lexical
    elif alpha == 1.0:
        scores = pool.semantic
    else:
        scores = alpha * pool.semantic + (1.0 - alpha) * pool.lexical
    if not np.isfinite(scores).all():
        raise ValueError("Convex fusion produced non-finite scores.")
    # Pools are already ordered by numeric passage ID. Stable sorting retains
    # that deterministic tie-break without score rounding or an epsilon.
    return np.argsort(-scores, kind="stable")[:k]


def ranking_ndcg(grades, ranking, discount, idcg):
    if idcg == 0.0:
        return 0.0
    dcg = float(np.dot(grades[ranking], discount[:len(ranking)]))
    value = dcg / idcg
    if not math.isfinite(value) or not -ENDPOINT_TOLERANCE <= value <= 1.0 + ENDPOINT_TOLERANCE:
        raise ValueError(f"Invalid NDCG value: {value}.")
    return value


def evaluate(raw_path, method_paths, *, k=1000, expected_queries=15,
             allow_endpoint_mismatch=False):
    """Read all seven files and return metrics; never write or display a plot."""
    if set(method_paths) != set(METHODS):
        raise ValueError("Exactly the six normalization method files are required.")
    if expected_queries is not None and (type(expected_queries) is not int or expected_queries < 1):
        raise ValueError("expected_queries must be a positive integer or None.")
    discount = discount_at(k)
    raw_rows, raw_identity = load_graded(raw_path)
    raw = align_pools(raw_rows)
    if expected_queries is not None and len(raw) != expected_queries:
        raise ValueError(f"Expected {expected_queries} queries in the raw union, found {len(raw)}.")
    # These denominators are computed exactly once and reused for every
    # normalization and every alpha, including when all grades are zero.
    idcgs = {qid: ideal_dcg(pool.grades, discount) for qid, pool in raw.items()}
    reference_rankings = {
        qid: {alpha: fused_ranking(pool, alpha, k) for alpha in (0.0, 1.0)}
        for qid, pool in raw.items()
    }
    reference_endpoints = {
        qid: {alpha: ranking_ndcg(pool.grades, ranking, discount, idcgs[qid])
              for alpha, ranking in reference_rankings[qid].items()}
        for qid, pool in raw.items()
    }
    report = {
        "metric": "NDCG", "k": k, "gain": "linear (g(r) = r)",
        "fusion": "alpha * semantic_score + (1 - alpha) * lexical_score",
        "tie_break": "ascending numeric passage_id, then string for equal numeric IDs",
        "alphas": list(ALPHAS), "query_count": len(raw),
        "pair_count": sum(len(pool.passage_ids) for pool in raw.values()),
        "query_ids": list(raw), "idcg_by_query": idcgs,
        "zero_idcg_query_ids": [qid for qid, value in idcgs.items() if value == 0.0],
        "inputs": {"raw": raw_identity}, "methods": {},
        "endpoint_check": {"tolerance": ENDPOINT_TOLERANCE, "passed": True,
                           "metric_mismatches": [], "ranking_mismatches": []},
    }
    for method in METHODS:
        rows, identity = load_graded(method_paths[method])
        pools = align_pools(rows, raw, method=method)
        report["inputs"][method] = identity
        per_query = {}
        for qid, pool in pools.items():
            values = []
            for alpha in ALPHAS:
                ranking = fused_ranking(pool, alpha, k)
                value = ranking_ndcg(pool.grades, ranking, discount, idcgs[qid])
                values.append(value)
                if alpha in (0.0, 1.0):
                    expected = reference_endpoints[qid][alpha]
                    if not math.isclose(value, expected, rel_tol=0.0, abs_tol=ENDPOINT_TOLERANCE):
                        report["endpoint_check"]["metric_mismatches"].append({
                            "method": method, "query_id": qid, "alpha": alpha,
                            "actual_ndcg": value, "raw_reference_ndcg": expected,
                        })
                    different = int(np.count_nonzero(ranking != reference_rankings[qid][alpha]))
                    if different:
                        report["endpoint_check"]["ranking_mismatches"].append({
                            "method": method, "query_id": qid, "alpha": alpha,
                            "different_rank_positions": different,
                        })
            per_query[qid] = values
        means = [math.fsum(values[index] for values in per_query.values()) / len(raw)
                 for index in range(len(ALPHAS))]
        best = int(np.argmax(means))
        report["methods"][method] = {"mean_ndcg": means, "per_query_ndcg": per_query,
                                      "best_tested_alpha": ALPHAS[best],
                                      "best_mean_ndcg": means[best]}
        LOGGER.info("%s: best tested alpha=%.2f, mean NDCG@%s=%.8f", method, ALPHAS[best], k, means[best])
    report["endpoint_check"]["passed"] = not report["endpoint_check"]["metric_mismatches"]
    report["endpoint_check"]["raw_mean_at_alpha_0"] = math.fsum(
        values[0.0] for values in reference_endpoints.values()) / len(raw)
    report["endpoint_check"]["raw_mean_at_alpha_1"] = math.fsum(
        values[1.0] for values in reference_endpoints.values()) / len(raw)
    for identity in report["inputs"].values():
        current = Path(identity["path"]).stat()
        if (current.st_size, current.st_mtime_ns) != (identity["size"], identity["mtime_ns"]):
            raise RuntimeError(f"Evaluation input changed: {identity['path']}")
    if not report["endpoint_check"]["passed"]:
        first = report["endpoint_check"]["metric_mismatches"][0]
        message = (f"Endpoint mismatch: {first}. Check score precision, collapsed ties and "
                   "normalization monotonicity. Endpoints were not forced to agree.")
        if not allow_endpoint_mismatch:
            raise ValueError(message + " Use --allow-endpoint-mismatch only to inspect the actual curves.")
        LOGGER.warning(message)
    elif report["endpoint_check"]["ranking_mismatches"]:
        LOGGER.warning("Endpoint NDCGs agree, but some top-k orders differ; see ranking_mismatches in the metrics report.")
    return report


def make_plot(report):
    """Build the reference-style plot without saving or displaying it."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, MultipleLocator

    with plt.rc_context({"font.family": "serif", "mathtext.fontset": "dejavuserif"}):
        figure, axis = plt.subplots(figsize=(8.5, 5.8))
        handles = {}
        for method in METHODS:
            label, color, linestyle = STYLES[method]
            handles[method], = axis.plot(
                report["alphas"], report["methods"][method]["mean_ndcg"],
                color=color, linestyle=linestyle, marker="o", markersize=4,
                linewidth=1.5, label=label,
            )
        axis.set_xlabel(r"$\alpha$ (semantic weight)", fontsize=13)
        axis.set_ylabel(f"Mean NDCG@{report['k']}", fontsize=13)
        axis.set_xlim(0.0, 1.0)
        axis.set_xticks(np.linspace(0.0, 1.0, 6))
        axis.xaxis.set_minor_locator(MultipleLocator(0.05))
        axis.yaxis.set_major_locator(MaxNLocator(nbins=6))
        values = [value for method in METHODS for value in report["methods"][method]["mean_ndcg"]]
        lower, upper = min(values), max(values)
        padding = (upper - lower) * 0.08 if upper > lower else 0.025
        axis.set_ylim(max(0.0, lower - padding), min(1.0, upper + padding))
        axis.tick_params(labelsize=11)
        legend_order = (METHODS[0], METHODS[3], METHODS[1], METHODS[4], METHODS[2], METHODS[5])
        axis.legend([handles[method] for method in legend_order],
                    [STYLES[method][0] for method in legend_order],
                    loc="lower left", bbox_to_anchor=(0.0, 1.04, 1.0, 0.2),
                    ncol=3, mode="expand", borderaxespad=0.0, fontsize=11,
                    frameon=True, handlelength=2.8)
        figure.subplots_adjust(left=0.13, right=0.97, bottom=0.19, top=0.76)
        figure.text(0.55, 0.045, "MS MARCO", ha="center", fontsize=16)
    return figure, axis


def _publish(staging, destination, overwrite):
    if overwrite:
        staging.replace(destination)
    else:
        os.link(staging, destination)
        staging.unlink()


def save_outputs(report, figure_path, metrics_path, *, dpi=200, show=False, overwrite=False):
    if type(dpi) is not int or dpi < 1:
        raise ValueError("dpi must be a positive integer.")
    figure_path, metrics_path = (Path(path).expanduser().resolve() for path in (figure_path, metrics_path))
    inputs = {Path(item["path"]).resolve() for item in report["inputs"].values()}
    staging_figure = figure_path.with_name(figure_path.name + ".tmp")
    staging_metrics = metrics_path.with_name(metrics_path.name + ".tmp")
    targets = (figure_path, metrics_path, staging_figure, staging_metrics)
    if len(set(targets)) != len(targets) or inputs.intersection(targets):
        raise ValueError("Figure/report outputs and staging files must differ from each other and all inputs.")
    format_name = figure_path.suffix.lower().removeprefix(".")
    if format_name not in ("png", "pdf", "svg") or metrics_path.suffix.lower() != ".json":
        raise ValueError("Use a PNG/PDF/SVG figure path and a .json metrics path.")
    for path in (figure_path, metrics_path):
        if path.exists() and not overwrite:
            raise FileExistsError(f"Output exists: {path}; use --overwrite to regenerate this derived output.")
    for path in (staging_figure, staging_metrics):
        if path.exists():
            raise FileExistsError(f"Staging output exists: {path}; resolve it or choose a new output path.")
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    figure = None
    owned_staging = []
    try:
        figure, _ = make_plot(report)
        with staging_figure.open("xb") as destination:
            owned_staging.append(staging_figure)
            figure.savefig(destination, format=format_name, dpi=dpi, bbox_inches="tight")
        with staging_metrics.open("x", encoding="utf-8", newline="\n") as destination:
            owned_staging.append(staging_metrics)
            json.dump(report, destination, indent=2, allow_nan=False)
            destination.write("\n")
        _publish(staging_figure, figure_path, overwrite)
        _publish(staging_metrics, metrics_path, overwrite)
        LOGGER.info("Saved plot: %s", figure_path)
        LOGGER.info("Saved metrics: %s", metrics_path)
        if show:
            plt.show()
    finally:
        if figure is not None:
            plt.close(figure)
        for path in owned_staging:
            path.unlink(missing_ok=True)
    return figure_path, metrics_path


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=PROJECT_ROOT / "output")
    parser.add_argument("--prefix", default="msmarco-15-query")
    parser.add_argument("--raw", type=Path, help="Override the raw graded reference JSON.")
    parser.add_argument("--k", type=int, default=1000)
    parser.add_argument("--expected-queries", type=int, default=15)
    parser.add_argument("--figure", type=Path, help="Figure destination; default: <input-dir>/<prefix>-ndcg-at-<k>-vs-alpha.png.")
    parser.add_argument("--metrics", type=Path, help="JSON report destination; default: same default stem with .json.")
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--show", action="store_true", help="Also open the figure window after saving.")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing derived plot/metrics outputs only.")
    parser.add_argument("--allow-endpoint-mismatch", action="store_true", help="Diagnostic mode: export actual curves even if endpoint NDCGs disagree.")
    return parser


def main():
    parser = make_parser()
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        if args.k < 1 or args.expected_queries < 1 or args.dpi < 1:
            raise ValueError("k, expected-queries and dpi must be positive.")
        directory = args.input_dir.expanduser().resolve()
        raw = args.raw or directory / f"{args.prefix}-raw-relevance-graded.json"
        methods = {method: directory / f"{args.prefix}-{method}-relevance-graded.json" for method in METHODS}
        stem = f"{args.prefix}-ndcg-at-{args.k}-vs-alpha"
        figure = args.figure or directory / f"{stem}.png"
        metrics = args.metrics or directory / f"{stem}.json"
        report = evaluate(raw, methods, k=args.k, expected_queries=args.expected_queries,
                          allow_endpoint_mismatch=args.allow_endpoint_mismatch)
        LOGGER.info("Evaluated %s query pools, %s pairs, 6 methods and 21 alpha values; linear gain.",
                    report["query_count"], f"{report['pair_count']:,}")
        save_outputs(report, figure, metrics, dpi=args.dpi, show=args.show, overwrite=args.overwrite)
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted. Input datasets were not modified.\n")
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
