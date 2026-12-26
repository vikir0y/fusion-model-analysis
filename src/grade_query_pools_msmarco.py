"""Grade complete pools for uniformly sampled queries, then export six normalizations.

Defaults: 8,000 queries, seed 42, raw FlatIP candidates, and gpt-6-luna.
Use --prepare-only to freeze and count the selected pairs without API requests.
Use --resume after interrupted grading, or --normalize-only to reuse raw grades.
Use --first-queries 20 to take the first 20 complete pools from the frozen
8,000-query experiment, importing its saved grades into a separate checkpoint.
The existing samp_20k_pairs_msmarco worker supplies the prompt and API behavior.
"""

import argparse
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import random
import re
import sqlite3

if __package__:
    from . import samp_20k_pairs_msmarco as grader
else:
    import samp_20k_pairs_msmarco as grader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "output" / "dev-flat-unnorm-k1000.json"
LOGGER = logging.getLogger(__name__)
METHODS = (
    "min-max", "theoretical-min-max", "z-score",
    "min-max-lex", "theoretical-min-max-lex", "z-score-lex",
)
GRADED_FIELDS = grader.FIELDS | {"relevance_score"}
MAX_POOL_SIZE = 2000


@dataclass(frozen=True)
class ExperimentPaths:
    directory: Path
    prefix: str
    normalization_directory: Path

    @property
    def selection(self):
        return self.directory / f"{self.prefix}-selection.json"

    @property
    def subset(self):
        return self.directory / f"{self.prefix}-candidates-raw.json"

    @property
    def raw(self):
        return self.directory / f"{self.prefix}-raw-relevance-graded.json"

    @property
    def checkpoint(self):
        return self.raw.with_name(self.raw.name + ".checkpoint.sqlite3")

    @property
    def report(self):
        return self.normalization_directory / f"{self.prefix}-normalization.json"

    @property
    def lock(self):
        return self.directory / f"{self.prefix}.lock"

    def normalized(self, method):
        return self.normalization_directory / f"{self.prefix}-{method}-relevance-graded.json"


def temporary(path):
    return path.with_name(path.name + ".tmp")


def fingerprint(path):
    """Hash a generated artifact without loading it into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        while block := source.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def write_metadata(path, value, *, replace=False):
    """Replace only this experiment's small metadata after a complete write."""
    staging = path.with_name(path.name + ".new")
    if not replace and path.exists():
        raise FileExistsError(path)
    if staging.exists():
        # A valid old metadata file establishes ownership of its interrupted
        # replacement. For the first write, require a readable matching stage.
        owner_path = path if path.exists() else staging
        try:
            owner = json.loads(owner_path.read_text(encoding="utf-8"))
        except (ValueError, UnicodeError) as error:
            raise FileExistsError(f"Cannot recognize metadata staging file: {staging}") from error
        if (not isinstance(owner, dict) or owner.get("identity") != value.get("identity")
                or owner.get("query_ids") != value.get("query_ids")):
            raise FileExistsError(f"Metadata staging belongs to different inputs: {staging}")
        staging.unlink()
    with staging.open("x", encoding="utf-8", newline="\n") as destination:
        json.dump(value, destination, indent=2, allow_nan=False)
        destination.write("\n")
    if replace:
        staging.replace(path)
    else:
        publish(staging, path)


def publish(staging, destination):
    """Publish exclusively, including when another writer creates the destination."""
    os.link(staging, destination)
    staging.unlink()


@contextmanager
def experiment_lock(path):
    try:
        with path.open("x", encoding="utf-8") as destination:
            destination.write(f"pid={os.getpid()}\n")
    except FileExistsError as error:
        raise FileExistsError(
            f"Experiment lock exists: {path}. Stop the previous process before "
            "removing a stale lock or use another experiment prefix."
        ) from error
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


class ArrayWriter:
    def __init__(self, path):
        self.file = path.open("xb")
        self.digest = hashlib.sha256()
        self.count = 0
        self._write(b"[\n")

    def _write(self, value):
        self.file.write(value)
        self.digest.update(value)

    def append(self, row):
        encoded = json.dumps(row, allow_nan=False).encode("utf-8")
        self._write((b",\n" if self.count else b"") + encoded)
        self.count += 1

    def finish(self):
        self._write(b"\n]\n")
        self.file.close()
        return {"sha256": self.digest.hexdigest(), "pairs": self.count}

    def close(self):
        self.file.close()


def prepare_selection(args, paths):
    queries = grader.load_queries(args.queries)
    if args.query_count > len(queries):
        raise ValueError(f"Requested {args.query_count} queries but the TSV contains {len(queries)}.")
    identity = {
        "files": [grader.file_identity(path) for path in (args.input, args.queries, args.corpus)],
        "query_count": args.query_count, "seed": args.seed,
    }
    parent = getattr(args, "parent_context", None)
    if parent:
        selected = parent["query_ids"]
        identity.update(selection_mode="first-query-pools",
                        parent_selection=grader.file_identity(parent["path"]),
                        parent_selection_sha256=parent["sha256"])
    else:
        selected = random.Random(args.seed).sample(list(queries), args.query_count)
    if paths.selection.exists():
        manifest = json.loads(paths.selection.read_text(encoding="utf-8"))
        if (manifest.get("schema_version") != 1 or manifest.get("identity") != identity
                or manifest.get("query_ids") != selected):
            raise ValueError("Selection inputs, seed or query count differ; use a new prefix/output directory.")
    else:
        if paths.subset.exists() or temporary(paths.subset).exists():
            raise FileExistsError("Candidate subset exists without a matching selection manifest.")
        manifest = {"schema_version": 1, "identity": identity, "query_ids": selected, "prepared": None}
        write_metadata(paths.selection, manifest)

    prepared = manifest.get("prepared")
    if prepared is not None:
        counts = prepared.get("counts", {})
        if (set(counts) != set(selected) or any(type(n) is not int or not 1 <= n <= MAX_POOL_SIZE for n in counts.values())
                or prepared.get("pairs") != sum(counts.values())
                or not paths.subset.is_file() or grader.file_identity(paths.subset) != prepared.get("file")):
            raise ValueError("Prepared candidate subset or its selection metadata changed.")
        if fingerprint(paths.subset) != prepared.get("sha256"):
            raise ValueError("Prepared candidate subset content changed.")
        LOGGER.info("Reusing %s pairs for %s frozen queries", f"{prepared['pairs']:,}", len(selected))
        return manifest

    # These artifacts belong to this locked, unfinished preparation only.
    temporary(paths.subset).unlink(missing_ok=True)
    if paths.subset.exists():
        if paths.checkpoint.exists() or paths.raw.exists():
            raise FileExistsError("Uncommitted subset has grading artifacts; use another prefix instead of replacing it.")
        # Preparation can stop between publishing the subset and recording its
        # fingerprint. No grading has started, so rebuild this owned subset.
        paths.subset.unlink()
    wanted = set(selected)
    counts = {qid: 0 for qid in selected}
    completed, current, passages = set(), None, set()
    writer = ArrayWriter(temporary(paths.subset))
    try:
        with closing(grader.iter_candidates(args.input)) as candidates:
            for candidate in candidates:
                row = candidate.record
                qid, pid = row["query_id"], row["passage_id"]
                if parent and qid not in wanted:
                    # The parent is already prepared and fingerprint-checked.
                    # Stop only after the complete last selected query group.
                    break
                if qid != current:
                    if qid in completed:
                        raise ValueError(f"Noncontiguous candidate group for query {qid}.")
                    if qid not in queries:
                        raise ValueError(f"Candidate query {qid} is absent from the query TSV.")
                    if current is not None:
                        completed.add(current)
                    current, passages = qid, set()
                if pid in passages:
                    raise ValueError(f"Duplicate candidate pair ({qid}, {pid}).")
                passages.add(pid)
                if len(passages) > MAX_POOL_SIZE:
                    raise ValueError(f"Query {qid} exceeds the expected {MAX_POOL_SIZE}-candidate union.")
                if qid in wanted:
                    counts[qid] += 1
                    writer.append(row)
                if (candidate.row_id + 1) % args.log_every == 0:
                    LOGGER.info("Scanned %s source pairs; retained %s", f"{candidate.row_id + 1:,}", f"{writer.count:,}")
        missing = [qid for qid, count in counts.items() if count == 0]
        if missing:
            raise ValueError(f"Selected queries absent from candidate input: {missing[:20]} ({len(missing)} total).")
        if parent and counts != {qid: parent["manifest"]["prepared"]["counts"][qid] for qid in selected}:
            raise ValueError("The first-query subset does not contain each complete parent query pool.")
        if identity["files"] != [grader.file_identity(path) for path in (args.input, args.queries, args.corpus)]:
            raise RuntimeError("An input changed during selection preparation.")
        prepared = writer.finish()
        publish(temporary(paths.subset), paths.subset)
        prepared.update(file=grader.file_identity(paths.subset), counts=counts)
        manifest["prepared"] = prepared
        write_metadata(paths.selection, manifest, replace=True)
    except BaseException:
        writer.close()
        temporary(paths.subset).unlink(missing_ok=True)
        raise
    LOGGER.info("Prepared %s pairs across %s queries; maximum %s pairs/query. No API requests during preparation.",
                f"{prepared['pairs']:,}", len(selected), max(counts.values()))
    return manifest


def iter_graded(path):
    """Read the project's bounded-row JSON layout with the five-field schema."""
    decoder = json.JSONDecoder()
    opened = closed = have_rows = comma = False
    with Path(path).open("r", encoding="utf-8-sig") as source:
        for number, line in enumerate(source, 1):
            text = line.strip()
            if not text:
                continue
            if closed:
                raise ValueError("Content after graded JSON array.")
            if not opened:
                if text not in ("[", "[]"):
                    raise ValueError("Expected one graded JSON object per line inside an array.")
                opened, closed = True, text == "[]"
                continue
            if text == "]":
                if have_rows and comma:
                    raise ValueError("Trailing comma in graded JSON array.")
                closed = True
                continue
            if have_rows and not comma:
                raise ValueError("Missing comma between graded rows.")
            row, end = decoder.raw_decode(text)
            suffix = text[end:].strip()
            if suffix not in ("", ",") or not isinstance(row, dict) or row.keys() != GRADED_FIELDS:
                raise ValueError(f"Invalid graded schema at line {number}.")
            for field in ("query_id", "passage_id"):
                value = row[field]
                if not isinstance(value, str) or not value.isascii() or not value.isdigit():
                    raise ValueError(f"Invalid {field} at line {number}.")
            for field in ("lexical_score", "semantic_score"):
                value = row[field]
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError(f"Non-finite or nonnumeric {field} at line {number}.")
            if type(row["relevance_score"]) is not int or not 0 <= row["relevance_score"] <= 3:
                raise ValueError(f"Invalid relevance grade at line {number}.")
            have_rows, comma = True, suffix == ","
            yield row
    if not opened or not closed:
        raise ValueError("Incomplete graded JSON array.")


def normalization_values(values, infimum):
    """Compute MM/TMM/population Z in FP64 with an explicit constant guard."""
    if not values or not all(math.isfinite(value) for value in values):
        raise ValueError("Normalization requires nonempty, finite scores.")
    minimum, maximum = min(values), max(values)
    span, theoretical_span = maximum - minimum, maximum - infimum
    if not math.isfinite(span) or not math.isfinite(theoretical_span):
        raise ValueError("Score range exceeds finite FP64 arithmetic.")
    mm = [(value - minimum) / span for value in values] if span != 0.0 else [0.0] * len(values)
    tmm = [(value - infimum) / theoretical_span for value in values] if theoretical_span != 0.0 else [0.0] * len(values)
    # Centered/scaled coordinates avoid cancellation for large offsets.
    # Z(a*x+b) == Z(x) for positive a, so MM coordinates give the same Z.
    mean_mm = math.fsum(mm) / len(mm)
    std_mm = math.sqrt(math.fsum((value - mean_mm) ** 2 for value in mm) / len(mm))
    z = [(value - mean_mm) / std_mm for value in mm] if std_mm != 0.0 else [0.0] * len(mm)
    stats = {"min": minimum, "max": maximum,
             "mean": minimum + span * mean_mm, "std": span * std_mm}
    if not all(math.isfinite(value) for group in (mm, tmm, z) for value in group):
        raise ValueError("Normalization produced non-finite scores.")
    return {"min-max": mm, "theoretical-min-max": tmm, "z-score": z}, stats


def _normalization_identity(paths, manifest):
    return {"schema_version": 1, "raw": grader.file_identity(paths.raw),
            "selection_sha256": fingerprint(paths.selection), "ddof": 0,
            "zero_denominator": 0.0, "infima": {"lexical": 0.0, "semantic": -1.0}}


def grading_identity(input_path, args):
    return {
        "schema_version": 1,
        "files": [grader.file_identity(path) for path in (input_path, args.queries, args.corpus)],
        "model": args.model, "prompt_sha256": hashlib.sha256(grader.PROMPT.encode("utf-8")).hexdigest(),
        "max_output_tokens": args.max_output_tokens, "reasoning_effort": "none",
    }


def recover_raw_export(args, paths):
    """Discard only an unfinished export backed by the matching grading DB."""
    staging = temporary(paths.raw)
    if not staging.exists():
        return
    if not args.resume:
        raise FileExistsError(f"Raw export staging exists: {staging}; use --resume with its checkpoint.")
    identity = grading_identity(paths.subset, args)
    with closing(grader.Checkpoint(paths.checkpoint, identity, resume=True)):
        staging.unlink()
    LOGGER.info("Removed unfinished raw JSON export; saved checkpoint grades will be reused.")


def configure_parent(args):
    """Select a source-order prefix of an existing, frozen query experiment."""
    if args.first_queries is None:
        if args.from_selection is not None:
            raise ValueError("--from-selection requires --first-queries.")
        return None
    if args.first_queries < 1:
        raise ValueError("--first-queries must be positive.")
    path = (args.from_selection or PROJECT_ROOT / "output" / "msmarco-8k-query-selection.json").expanduser().resolve()
    if not path.name.endswith("-selection.json"):
        raise ValueError("Parent selection must use the experiment's *-selection.json filename.")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    prepared = manifest.get("prepared")
    if manifest.get("schema_version") != 1 or not prepared or not isinstance(prepared.get("counts"), dict):
        raise ValueError("Parent selection is not a completed preparation manifest.")
    files = manifest["identity"]["files"]
    if (len(files) != 3 or [grader.file_identity(item["path"]) for item in files] != files
            or files[1] != grader.file_identity(args.queries) or files[2] != grader.file_identity(args.corpus)):
        raise ValueError("Parent source files, queries or corpus differ from the frozen experiment.")
    subset = Path(prepared["file"]["path"]).resolve()
    if grader.file_identity(subset) != prepared["file"] or fingerprint(subset) != prepared["sha256"]:
        raise ValueError("Parent candidate subset changed.")
    if args.first_queries > len(prepared["counts"]):
        raise ValueError("Requested more first queries than the parent experiment contains.")
    selected, current = [], None
    with closing(grader.iter_candidates(subset)) as candidates:
        for candidate in candidates:
            qid = candidate.record["query_id"]
            if qid != current:
                if len(selected) == args.first_queries:
                    break
                if qid in selected or qid not in prepared["counts"]:
                    raise ValueError("Invalid parent query grouping or membership.")
                selected.append(qid)
                current = qid
    if len(selected) != args.first_queries:
        raise ValueError("Parent subset contains fewer query pools than requested.")
    args.input, args.query_count = subset, args.first_queries
    parent_paths = ExperimentPaths(path.parent, path.name.removesuffix("-selection.json"), path.parent)
    return {"path": path, "sha256": fingerprint(path), "manifest": manifest,
            "query_ids": selected, "paths": parent_paths}


def import_parent_grades(args, paths):
    """Copy compatible judgments to remapped child rows, reading the parent only."""
    parent = getattr(args, "parent_context", None)
    if not parent:
        return False
    parent_paths = parent["paths"]
    if parent_paths.lock.exists():
        raise RuntimeError("The parent grading lock is present. Stop the 8,000-query job with Ctrl+C before grading the first-query subset.")
    if not parent_paths.checkpoint.is_file():
        LOGGER.info("Parent checkpoint is absent; selected pairs will be graded in the new experiment.")
        return False
    with closing(sqlite3.connect(parent_paths.checkpoint.as_uri() + "?mode=ro", uri=True)) as source:
        source.execute("PRAGMA query_only=ON")
        source.execute("BEGIN")
        stored = source.execute("SELECT value FROM metadata WHERE key='identity'").fetchone()
        if stored is None or json.loads(stored[0]) != grading_identity(Path(parent["manifest"]["prepared"]["file"]["path"]), args):
            raise ValueError("Parent grades use different inputs, model, prompt or generation settings.")
        with closing(grader.iter_candidates(paths.subset)) as candidates:
            child_rows = {(row.record["query_id"], row.record["passage_id"]): row for row in candidates}
        seen, imported = set(), 0
        with closing(grader.Checkpoint(paths.checkpoint, grading_identity(paths.subset, args),
                                       resume=paths.checkpoint.exists())) as child:
            for raw, grade, response, tokens, request_id, error in source.execute(
                    "SELECT candidate,grade,response,tokens,request_id,error FROM judgments ORDER BY row_id"):
                record = json.loads(raw)
                key = (record.get("query_id"), record.get("passage_id"))
                if key not in child_rows:
                    continue
                candidate = child_rows[key]
                if record.keys() != grader.FIELDS or any(record[field] != candidate.record[field] for field in grader.FIELDS):
                    raise ValueError(f"Parent judgment scores/IDs differ for pair {key}.")
                if key in seen:
                    raise ValueError(f"Duplicate parent judgment for pair {key}.")
                seen.add(key)
                if grade is None and error == grader.GRADE_FORMAT_ERROR:
                    grade = grader._parse_relevance_grade(response)
                if grade is None:
                    continue
                if type(grade) is not int or not 0 <= grade <= 3:
                    raise ValueError(f"Invalid parent grade for pair {key}.")
                before = sum(child.counts.values())
                child.save(candidate, grader.Judgment(grade, response, tokens, request_id))
                imported += sum(child.counts.values()) - before
            child.set_meta("imported_parent_checkpoint", str(parent_paths.checkpoint))
            child.connection.commit()
    LOGGER.info("Imported %s saved parent grades into the separate checkpoint; missing pairs remain pending.", f"{imported:,}")
    return True


def _publish_normalizations(paths, report):
    """Resume a ready publication without recomputing grades or scores."""
    for method in METHODS:
        final = paths.normalized(method)
        staging = temporary(final)
        expected = report["files"][method]
        path = final if final.exists() else staging
        if (not path.is_file() or path.stat().st_size != expected["size"]
                or fingerprint(path) != expected["sha256"]):
            raise ValueError(f"Normalization artifact changed or is missing: {path}")
        if final.exists():
            if staging.exists():
                if fingerprint(staging) != expected["sha256"]:
                    raise ValueError(f"Unexpected staging file: {staging}")
                staging.unlink()
        else:
            publish(staging, final)
    report["state"] = "complete"
    report["output_files"] = {method: grader.file_identity(paths.normalized(method)) for method in METHODS}
    write_metadata(temporary(paths.report), report, replace=True)
    publish(temporary(paths.report), paths.report)
    return report


def normalize_graded(paths, manifest):
    """Match every raw grade to the frozen subset, then publish all six variants."""
    identity = _normalization_identity(paths, manifest)
    if paths.report.exists():
        report = json.loads(paths.report.read_text(encoding="utf-8"))
        if report.get("identity") != identity or report.get("state") != "complete":
            raise ValueError("Existing normalization report belongs to different raw grades or settings.")
        for method in METHODS:
            if grader.file_identity(paths.normalized(method)) != report["output_files"][method]:
                raise ValueError(f"Completed normalized output changed: {paths.normalized(method)}")
        if temporary(paths.report).exists():
            if fingerprint(temporary(paths.report)) != fingerprint(paths.report):
                raise ValueError("Unrecognized staging file beside completed normalization report.")
            temporary(paths.report).unlink()
        LOGGER.info("All six normalized outputs are already complete; reusing them.")
        return report

    journal = temporary(paths.report)
    if journal.exists():
        report = json.loads(journal.read_text(encoding="utf-8"))
        if report.get("identity") != identity:
            raise ValueError("Normalization staging belongs to different inputs; select another --normalization-dir.")
        if report.get("state") in ("ready", "complete"):
            return _publish_normalizations(paths, report)
        if report.get("state") != "writing" or any(paths.normalized(method).exists() for method in METHODS):
            raise ValueError("Unrecognized normalization staging state.")
        for method in METHODS:
            temporary(paths.normalized(method)).unlink(missing_ok=True)
    else:
        for method in METHODS:
            if paths.normalized(method).exists() or temporary(paths.normalized(method)).exists():
                raise FileExistsError(f"Unrecognized existing normalization output: {paths.normalized(method)}")

    report = {"state": "writing", "identity": identity, "queries": {}, "files": {}}
    write_metadata(journal, report, replace=journal.exists())
    prepared = manifest["prepared"]
    counts = prepared["counts"]
    observed, total = {}, 0
    with ExitStack() as stack:
        writers = {}
        for method in METHODS:
            writers[method] = ArrayWriter(temporary(paths.normalized(method)))
            stack.callback(writers[method].close)

        def flush(rows):
            if not rows:
                return
            qid = rows[0]["query_id"]
            if qid in observed or qid not in counts or len(rows) != counts[qid]:
                raise ValueError(f"Incomplete, repeated or unexpected graded pool for query {qid}.")
            lexical, lexical_stats = normalization_values([row["lexical_score"] for row in rows], 0.0)
            semantic, semantic_stats = normalization_values([row["semantic_score"] for row in rows], -1.0)
            report["queries"][qid] = {"pairs": len(rows), "lexical": lexical_stats, "semantic": semantic_stats}
            for index, row in enumerate(rows):
                for method in METHODS:
                    base = method.removesuffix("-lex")
                    normalized = dict(row)
                    normalized["lexical_score"] = lexical[base][index]
                    if not method.endswith("-lex"):
                        normalized["semantic_score"] = semantic[base][index]
                    writers[method].append(normalized)
            observed[qid] = len(rows)

        with closing(grader.iter_candidates(paths.subset)) as expected, closing(iter_graded(paths.raw)) as graded:
            rows, current = [], None
            for row in graded:
                candidate = next(expected, None)
                if candidate is None or any(row[key] != candidate.record[key] for key in grader.FIELDS):
                    raise ValueError("Raw grades do not match the prepared candidates, IDs, scores or order.")
                qid = row["query_id"]
                if qid != current:
                    flush(rows)
                    rows, current = [], qid
                rows.append(row)
                if len(rows) > MAX_POOL_SIZE:
                    raise ValueError(f"Graded pool exceeds {MAX_POOL_SIZE} candidates.")
                total += 1
            flush(rows)
            if next(expected, None) is not None or observed != counts or total != prepared["pairs"]:
                raise ValueError("Grading is incomplete; normalization requires every selected pair to be graded.")
        if (grader.file_identity(paths.raw) != identity["raw"]
                or grader.file_identity(paths.subset) != prepared["file"]
                or fingerprint(paths.selection) != identity["selection_sha256"]):
            raise RuntimeError("A normalization input changed while it was being read.")
        for method, writer in writers.items():
            details = writer.finish()
            details["size"] = temporary(paths.normalized(method)).stat().st_size
            report["files"][method] = details
    report.update(state="ready", pairs=total, query_count=len(observed))
    write_metadata(journal, report, replace=True)
    result = _publish_normalizations(paths, report)
    LOGGER.info("Saved six normalized files for %s queries and %s pairs; no extra API requests.", len(observed), f"{total:,}")
    return result


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Raw candidate JSON, never the 500-pair sample by default.")
    parser.add_argument("--queries", type=Path, default=grader.DEFAULT_QUERIES)
    parser.add_argument("--corpus", type=Path, default=grader.DEFAULT_CORPUS)
    parser.add_argument("--query-count", type=int, default=8000)
    parser.add_argument("--first-queries", type=int, help="Take the first N complete pools from an existing prepared experiment; overrides random query sampling.")
    parser.add_argument("--from-selection", type=Path, help="Parent *-selection.json for --first-queries; default: output/msmarco-8k-query-selection.json.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "output")
    parser.add_argument("--prefix", help="Experiment filename prefix; default: msmarco-8k-query (derived from query count).")
    parser.add_argument("--normalization-dir", type=Path, help="Optional separate destination for the six normalized files.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true", help="Freeze and count complete selected pools without calling OpenAI.")
    mode.add_argument("--normalize-only", action="store_true", help="Normalize complete raw grades without calling OpenAI.")
    parser.add_argument("--resume", action="store_true", help="Resume the new experiment's grading checkpoint.")
    parser.add_argument("--model", default="gpt-6-luna")
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--rpm", type=int, default=300)
    parser.add_argument("--tpm", type=int, default=300000)
    parser.add_argument("--max-output-tokens", type=int, default=256)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--log-every", type=int, default=5_000_000)
    return parser


def run_experiment(args, *, client=None):
    if min(args.query_count, args.workers, args.batch_size, args.rpm, args.tpm,
           args.max_output_tokens, args.timeout, args.log_every) <= 0 or args.max_retries < 0:
        raise ValueError("Query count, workers, batch size and limits must be positive; retries cannot be negative.")
    for name in ("input", "queries", "corpus"):
        path = getattr(args, name).expanduser().resolve()
        if not path.is_file() and not (name == "input" and args.first_queries is not None):
            raise FileNotFoundError(path)
        setattr(args, name, path)
    args.parent_context = configure_parent(args)
    count_label = f"{args.query_count // 1000}k" if args.query_count % 1000 == 0 else str(args.query_count)
    prefix = args.prefix or f"msmarco-{count_label}-query"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", prefix):
        raise ValueError("--prefix must be a filename component containing letters, numbers, dots, underscores or hyphens.")
    directory = args.output_dir.expanduser().resolve()
    norm_directory = (args.normalization_dir or directory).expanduser().resolve()
    paths = ExperimentPaths(directory, prefix, norm_directory)
    sources = [args.input, args.queries, args.corpus]
    if args.parent_context:
        sources += [args.parent_context["path"], args.parent_context["paths"].checkpoint,
                    args.parent_context["paths"].lock]
    outputs = [paths.selection, paths.subset, paths.raw, paths.checkpoint, paths.report, paths.lock]
    outputs.extend(paths.normalized(method) for method in METHODS)
    reserved = outputs + [temporary(path) for path in outputs] + [path.with_name(path.name + ".new") for path in outputs]
    if len(set(sources + reserved)) != len(sources + reserved):
        raise ValueError("Source files and all experiment artifacts must have distinct paths.")
    if args.normalize_only and (not paths.raw.is_file() or not paths.selection.is_file()):
        raise FileNotFoundError("--normalize-only requires this experiment's selection manifest and complete raw grades.")
    if paths.raw.exists() and not paths.selection.is_file():
        raise FileExistsError("Raw grades exist without their selection manifest; use another experiment prefix.")
    if not args.prepare_only and not args.normalize_only and not paths.raw.exists():
        if args.parent_context and args.parent_context["paths"].lock.exists():
            raise RuntimeError("Stop the parent grading job with Ctrl+C and wait for it to exit before starting the first-query run.")
        if paths.checkpoint.exists() and not args.resume:
            raise FileExistsError(f"Checkpoint exists: {paths.checkpoint}; use --resume.")
        if args.resume and not paths.checkpoint.is_file():
            raise FileNotFoundError(f"Cannot resume without a checkpoint: {paths.checkpoint}")
        if args.resume and not paths.selection.is_file():
            raise FileNotFoundError("Cannot resume grading without its frozen selection manifest.")
        if client is None and not os.environ.get("OPENAI_API_KEY"):
            raise ValueError("Set OPENAI_API_KEY, or use --prepare-only for local preparation without API requests.")
        if paths.report.exists() or temporary(paths.report).exists() or any(
                paths.normalized(method).exists() or temporary(paths.normalized(method)).exists() for method in METHODS):
            raise FileExistsError("Normalized outputs already exist before grading; use a separate experiment prefix.")
        if temporary(paths.raw).exists() and not args.resume:
            raise FileExistsError(f"Interrupted raw export exists: {temporary(paths.raw)}; use --resume with its checkpoint.")
    directory.mkdir(parents=True, exist_ok=True)
    norm_directory.mkdir(parents=True, exist_ok=True)
    with experiment_lock(paths.lock):
        manifest = prepare_selection(args, paths)
        if args.prepare_only:
            return {"prepared": manifest["prepared"], "selection": paths.selection, "subset": paths.subset}
        if not paths.raw.exists():
            recover_raw_export(args, paths)
            imported_checkpoint = import_parent_grades(args, paths)
            grading = argparse.Namespace(
                input=paths.subset, queries=args.queries, corpus=args.corpus,
                output=paths.raw, checkpoint=paths.checkpoint, all_pairs=True,
                target_negatives=None, max_pairs=None, dry_run=False,
                model=args.model, workers=args.workers, batch_size=args.batch_size,
                rpm=args.rpm, tpm=args.tpm, max_output_tokens=args.max_output_tokens,
                max_retries=args.max_retries, timeout=args.timeout, resume=args.resume or imported_checkpoint,
            )
            result = grader.run_labeling(grading, client=client)
            if result["pairs"] != manifest["prepared"]["pairs"]:
                raise RuntimeError("Grading exported fewer pairs than the selected complete pools; normalization was not started.")
        else:
            LOGGER.info("Reusing raw graded output: %s; no grading requests.", paths.raw)
        report = normalize_graded(paths, manifest)
        return {"raw": paths.raw, "checkpoint": paths.checkpoint,
                "normalization_report": paths.report, "pairs": report["pairs"],
                "outputs": {method: paths.normalized(method) for method in METHODS}}


def main():
    parser = make_parser()
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        run_experiment(args)
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted. Saved grades are checkpointed; use --resume for grading or --normalize-only after raw export.\n")
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
