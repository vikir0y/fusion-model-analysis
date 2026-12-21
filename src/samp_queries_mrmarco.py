r"""Sample candidate pairs uniformly within each query, without replacement.

Run from the project root:
    .\.venv\Scripts\python.exe src\sampling_queries_mrmarco.py

Defaults: sample 500 pairs per query from output/dev-flat-k1000.json into
output/dev-flat-k1000-sampled-500-per-query.json, using random seed 42.
The input is the JSON array written by search_sem_lex.py: one object per line,
with all candidates for each query contiguous. Only one query's rows are held
in memory. Selected rows retain their original four fields and score values.
This step samples all candidates; it does not assign positive/negative labels.
"""

import argparse
import json
import logging
import math
import random
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "output" / "dev-flat-k1000.json"
FIELDS = {"query_id", "passage_id", "lexical_score", "semantic_score"}
LOGGER = logging.getLogger(__name__)


def _reject_constant(value):
    raise ValueError(f"Invalid JSON numeric constant: {value}.")


def _validate_record(record, line_number):
    if not isinstance(record, dict) or record.keys() != FIELDS:
        raise ValueError(f"Expected exactly {sorted(FIELDS)} at line {line_number}.")
    for field in ("query_id", "passage_id"):
        value = record[field]
        if not isinstance(value, str) or not value.isascii() or not value.isdigit():
            raise ValueError(f"Invalid {field} at line {line_number}: {value!r}.")
    for field in ("lexical_score", "semantic_score"):
        value = record[field]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"Invalid {field} at line {line_number}: {value!r}.")


def iter_candidate_rows(path):
    """Validate the project's JSON-array layout and yield IDs and original JSON."""
    decoder = json.JSONDecoder(parse_constant=_reject_constant)
    opened = closed = have_rows = comma = False
    with Path(path).open("r", encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, start=1):
            text = line.strip()
            if not text:
                continue
            if closed:
                raise ValueError(f"Unexpected content after the JSON array at line {line_number}.")
            if not opened:
                if text not in ("[", "[]"):
                    raise ValueError("Expected a JSON array with one candidate object per line, as written by search_sem_lex.py.")
                opened, closed = True, text == "[]"
                continue
            if text == "]":
                if have_rows and comma:
                    raise ValueError(f"Trailing comma before line {line_number}.")
                closed = True
                continue
            if have_rows and not comma:
                raise ValueError(f"Missing comma before the candidate at line {line_number}.")
            try:
                record, end = decoder.raw_decode(text)
            except ValueError as error:
                raise ValueError(f"Invalid candidate JSON at line {line_number}: {error}") from error
            suffix = text[end:].strip()
            if suffix not in ("", ","):
                raise ValueError(f"Expected one candidate object per line at line {line_number}.")
            _validate_record(record, line_number)
            have_rows, comma = True, suffix == ","
            yield record["query_id"], record["passage_id"], text[:end]
    if not opened or not closed:
        raise ValueError("The input JSON array is empty or incomplete; its closing bracket is missing.")


def sample_query_pairs(input_path=DEFAULT_INPUT, output_path=None, *,
                       samples_per_query=500, seed=42, log_every=1000):
    """Write a new JSON array containing a uniform fixed-size sample per query."""
    if samples_per_query < 1 or log_every < 1:
        raise ValueError("samples_per_query and log_every must be positive.")
    input_path = Path(input_path).expanduser().resolve()
    if output_path is None:
        output_path = PROJECT_ROOT / "output" / f"{input_path.stem}-sampled-{samples_per_query}-per-query.json"
    output_path = Path(output_path).expanduser().resolve()
    temporary = output_path.with_name(output_path.name + ".tmp")
    if input_path == output_path or input_path == temporary:
        raise ValueError("Input, output, and temporary output must be different files.")
    if not input_path.is_file():
        raise FileNotFoundError(f"Candidate input not found: {input_path}")
    if output_path.exists() or temporary.exists():
        raise FileExistsError(f"Output or temporary output already exists: {output_path}")
    before = input_path.stat()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    completed_queries = set()
    queries = input_pairs = sampled_pairs = 0
    current_query = None
    rows, passage_ids = [], set()
    started = time.monotonic()

    with temporary.open("x", encoding="utf-8", newline="\n") as destination:
        destination.write("[\n")

        def write_query(query_id):
            nonlocal queries, sampled_pairs
            if len(rows) < samples_per_query:
                raise ValueError(f"Query {query_id} has {len(rows)} candidates; cannot sample {samples_per_query} without replacement.")
            # Sorting the uniformly sampled indices preserves input order;
            # it does not change which candidate subset was selected.
            indices = sorted(rng.sample(range(len(rows)), samples_per_query))
            if sampled_pairs:
                destination.write(",\n")
            destination.write(",\n".join(rows[index] for index in indices))
            queries += 1
            sampled_pairs += samples_per_query
            if queries % log_every == 0:
                LOGGER.info("%s queries | %s input pairs | %s sampled pairs | %.1f min",
                            f"{queries:,}", f"{input_pairs:,}", f"{sampled_pairs:,}",
                            (time.monotonic() - started) / 60)

        for query_id, passage_id, row in iter_candidate_rows(input_path):
            if query_id != current_query:
                if current_query is not None:
                    write_query(current_query)
                if query_id in completed_queries:
                    raise ValueError(f"Query {query_id} appears in multiple groups; input candidates must be contiguous per query.")
                completed_queries.add(query_id)
                current_query = query_id
                rows.clear()
                passage_ids.clear()
            if passage_id in passage_ids:
                raise ValueError(f"Duplicate passage {passage_id} for query {query_id}.")
            passage_ids.add(passage_id)
            rows.append(row)
            input_pairs += 1
        if current_query is not None:
            write_query(current_query)
        destination.write("\n]\n")

    after = input_path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError("The input changed during sampling; the output remains a .tmp file.")
    if output_path.exists():
        raise FileExistsError(f"Output appeared during sampling: {output_path}")
    temporary.rename(output_path)
    LOGGER.info("Saved %s pairs for %s queries to %s (seed %s; %.1f min)",
                f"{sampled_pairs:,}", f"{queries:,}", output_path, seed,
                (time.monotonic() - started) / 60)
    return {"queries": queries, "input_pairs": input_pairs,
            "sampled_pairs": sampled_pairs, "samples_per_query": samples_per_query,
            "seed": seed, "output": str(output_path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Candidate JSON array from search_sem_lex.py.")
    parser.add_argument("--output", type=Path, help="New output JSON; existing files are never overwritten.")
    parser.add_argument("--samples-per-query", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42, help="Reproducible random seed (default: 42).")
    parser.add_argument("--log-every", type=int, default=1000, help="Log progress every N queries.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        LOGGER.info("Sampling %s pairs per query with seed %s from %s", args.samples_per_query, args.seed, args.input)
        sample_query_pairs(args.input, args.output, samples_per_query=args.samples_per_query,
                           seed=args.seed, log_every=args.log_every)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
