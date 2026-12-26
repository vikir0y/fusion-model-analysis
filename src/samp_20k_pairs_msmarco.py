r"""Grade sampled MS MARCO pairs with bounded, resumable OpenAI API requests.

Only an explicit run without --dry-run sends requests. Set OPENAI_API_KEY in
the terminal first. --target-negatives 20000 stops at 20,000 grades 0/1;
--all-pairs labels the complete input. Both modes save every judged pair.
Use --resume to reuse the SQLite checkpoint after an interrupted run.
"""

import argparse
from array import array
from collections import Counter
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
import logging
import math
import mmap
import os
from pathlib import Path
import random
import re
import sqlite3
import threading
import time


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "output" / "dev-flat-k1000-sampled-500-per-query.json"
DEFAULT_QUERIES = PROJECT_ROOT / "msmarco-dataset" / "queries" / "queries.dev.tsv"
DEFAULT_CORPUS = PROJECT_ROOT / "msmarco-dataset" / "collection" / "collection.tsv"
LOGGER = logging.getLogger(__name__)
FIELDS = {"query_id", "passage_id", "lexical_score", "semantic_score"}

PROMPT = """You are an expert judge of content. Use background knowledge only to interpret the passage; the passage itself must provide the answer.
Try to verify if the passage is relevant to the query

Use this relevance scale.
0 = The passage is unrelated and has nothing to do with the query.
1 = The passage is related to the topic but does not answer the query.
2 = The passage has some answer for the query, but the answer may be a bit unclear, or
    hidden amongst extraneous information.
3 = The passage directly and precisely answers the query.

Labeled examples

###
Query: can fever cause miscarriage early pregnancy
Passage: Body temperature may be abnormal due to fever (high temperature) or hypothermia (low temperature). A fever is indicated when body temperature rises about one degree or more over the normal temperature of 98.6 degrees Fahrenheit, according to the American Academy of Family Physicians.
Relevance category: 0

###
Query: define etruscans
Passage: The area of modern Piombino was settled since ancient times. During the Etruscan era the main city in the area was Populonia, now a frazione within the comune of Piombino.
Relevance category: 1

###
Query: are naturalization records public information
Passage: Public Library of Steubenville and Jefferson County Original primary records on microfilm, includes births, deaths, marriages, early deeds, Naturalizations, Newspapers of Jefferson County, Ohio, etc.
Relevance category: 2

###
Query: can fever cause miscarriage early pregnancy
Passage: If your body goes from 98.6 degrees to the temperature of a fever, it could keep the proteins from working properly and contribute to a miscarriage. In rare cases, it can cause birth defects. In some studies, fever during the first trimester has been linked to an increase in the risk of cleft palate, heart defects, and neural tube defects. These studies did not consider the underlying cause of the fevers, however, so there are questions about whether the cause for concern is the fever itself or whatever is causing the fever, such as an infection.
Relevance category: 3

###
Query: define bmt medical
Passage: Constant Elasticity Demand Curves. The elasticity of demand is the same at every point along a constant elasticity demand curve. Panel a of the figure shows five constant elasticity demand curves. A perfectly inelastic demand curve, where e = 0 everywhere, is a vertical straight line. The next most vertical demand curve in the figure is also inelastic, with a demand elasticity of -1/3 everywhere.
Relevance category: 0

###
Query: what the best way to get clothes white
Passage: Different bleaches have different concentrations. If you are only soaking your shirt, you may only need a few tablespoons or so. However, if you soak a large load of whites, you may need to add up to 1 cup. Generally, about 1/4 cup of bleach per gallon of water is recommended.
Relevance category: 1

###
Query: does mississippi have an income tax
Passage: In Mississippi, corporate income is subject to a state income tax. Mississippi income tax rates are: 3% - on the first $5,000 of taxable income. 4% - on the next $5,000 of taxable income. 5% - on remaining taxable income. Unless a company is taxable in another state, Mississippi corporate income tax is based on the companyâs net taxable. income.
Relevance category: 2

###
Query: dog day afternoon meaning
Passage: Its when its terribly hot that the dogs don't do anything but lay around. A dog's day is normally laying around and doing nothing.If you are doing the same,you are having a dog day afternoon. A hot an humid day when even dogs have no energy.
Relevance category: 3

Provide an explanation for the relevance and give your answer from one of the categories 0, 1, 2 or 3 only. One of the
categorical values is compulsory in the answer.

Instructions: Think about the question. Explain your judgment in 1-2 sentences. On the last line, write exactly one digit: 0, 1, 2, or 3. Include no other text on that line.

###
Query: {query}
Passage: {passage}

Explanation:
"""


@dataclass(frozen=True)
class Candidate:
    row_id: int
    end_offset: int
    record: dict
    raw: str
    has_comma: bool = True


@dataclass(frozen=True)
class Judgment:
    grade: int
    response: str
    tokens: int = 0
    request_id: str = ""


# BEGIN API WORKER
from collections import deque as _api_deque
from datetime import timezone as _api_timezone
from email.utils import parsedate_to_datetime as _api_parse_http_date


class InvalidJudgment(ValueError):
    """A completed response without a usable grade, retained for diagnosis."""

    def __init__(self, message, rawresponse, *, tokens=0, request_id=""):
        super().__init__(message)
        self.rawresponse = rawresponse
        self.raw_response = rawresponse
        self.response_text = rawresponse
        self.tokens = tokens
        self.request_id = request_id


GRADE_FORMAT_ERROR = "The last nonempty response line must be one grade digit from 0 to 3."


def _parse_relevance_grade(response_text):
    """Accept a bare final grade or a grade following sentence-ending punctuation."""
    if not isinstance(response_text, str):
        return None
    lines = [line.strip() for line in response_text.splitlines() if line.strip()]
    if not lines:
        return None
    last_line = lines[-1]
    if re.fullmatch(r"[0-3]", last_line):
        return int(last_line)
    # A completed explanation can omit the newline before its final grade.
    # Keep the whitespace-separated fallback and narrowly accept an attached
    # grade after a letter and sentence punctuation (e.g. "treat it.1").
    # Closing quotes can follow that punctuation, as in '..."trend." 0'.
    # Requiring a letter rejects decimal endings such as "score 1.0".
    match = re.search(r"[.!?][\"'\u2019\u201d]*[ \t]+([0-3])$", last_line)
    if match is None:
        match = re.search(r"(?<=[A-Za-z])[.!?][\"'\u2019\u201d]*([0-3])$", last_line)
    return int(match.group(1)) if match else None


class RateLimiter:
    """Share smooth request pacing and a conservative 60-second token budget."""

    def __init__(self, rpm, tpm):
        for name, value in (("rpm", rpm), ("tpm", tpm)):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a positive finite number.")
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a positive finite number.")
        self.rpm = rpm
        self.tpm = tpm
        self._lock = threading.Lock()
        self._history = _api_deque()
        self._tokens = 0
        self._next_request = 0.0

    def acquire(self, estimated_tokens, stop_event):
        if isinstance(estimated_tokens, bool) or not isinstance(estimated_tokens, int):
            raise ValueError("estimated_tokens must be a positive integer.")
        if estimated_tokens <= 0:
            raise ValueError("estimated_tokens must be a positive integer.")
        if estimated_tokens > self.tpm:
            raise ValueError(
                f"One request's conservative token budget ({estimated_tokens}) exceeds "
                f"the configured TPM limit ({self.tpm}). Increase --tpm or shorten the input."
            )
        while True:
            if stop_event.is_set():
                raise CancelledError("Stopped before an API request.")
            with self._lock:
                now = time.monotonic()
                cutoff = now - 60.0
                while self._history and self._history[0][0] <= cutoff:
                    _, expired_tokens = self._history.popleft()
                    self._tokens -= expired_tokens
                delay = max(0.0, self._next_request - now)
                if self._history and len(self._history) + 1 > self.rpm:
                    delay = max(delay, self._history[0][0] + 60.0 - now)
                excess = self._tokens + estimated_tokens - self.tpm
                if excess > 0:
                    for timestamp, reserved_tokens in self._history:
                        excess -= reserved_tokens
                        if excess <= 0:
                            delay = max(delay, timestamp + 60.0 - now)
                            break
                if delay <= 0:
                    if stop_event.is_set():
                        raise CancelledError("Stopped before an API request.")
                    self._history.append((now, estimated_tokens))
                    self._tokens += estimated_tokens
                    self._next_request = now + 60.0 / self.rpm
                    return
            if stop_event.wait(min(delay, 1.0)):
                raise CancelledError("Stopped while waiting for API rate limits.")


def _api_wait(seconds, stop_event):
    deadline = time.monotonic() + seconds
    while True:
        if stop_event.is_set():
            raise CancelledError("Stopped before retrying an API request.")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        if stop_event.wait(min(remaining, 1.0)):
            raise CancelledError("Stopped while waiting to retry an API request.")


def _api_retry_after(error):
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", {})
    headers = {str(key).lower(): value for key, value in headers.items()}
    for name, divisor in (("retry-after-ms", 1000.0), ("retry-after", 1.0)):
        value = headers.get(name)
        if value is None:
            continue
        try:
            seconds = float(value) / divisor
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(seconds) and seconds >= 0:
            return seconds
    value = headers.get("retry-after")
    if value is not None:
        try:
            when = _api_parse_http_date(str(value))
            if when.tzinfo is None:
                when = when.replace(tzinfo=_api_timezone.utc)
            seconds = when.timestamp() - time.time()
            if math.isfinite(seconds):
                return max(0.0, seconds)
        except (TypeError, ValueError, OverflowError):
            pass
    return None


def _api_retryable(error):
    # Import lazily so dry runs do not require the optional API SDK.
    from openai import APIConnectionError

    if isinstance(error, APIConnectionError):
        return True  # Includes APITimeoutError.
    status = getattr(error, "status_code", None)
    if status in (408, 409) or (isinstance(status, int) and 500 <= status <= 599):
        return True
    if status != 429:
        return False
    code = str(getattr(error, "code", "") or "").lower()
    kind = str(getattr(error, "type", "") or "").lower()
    if any(word in code or word in kind for word in ("quota", "billing", "payment", "credit")):
        return False
    return code in {"rate_limit_exceeded", "slow_down"} or kind in {
        "rate_limit_exceeded", "slow_down"
    }


def _api_response_metadata(response):
    usage = getattr(response, "usage", None)
    tokens = getattr(usage, "total_tokens", 0) or 0
    if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0:
        tokens = 0
    return tokens, str(getattr(response, "_request_id", "") or "")


def judge_pair(candidate, query, passage, *, client, model, limiter, stop_event,
               max_output_tokens=256, max_retries=5):
    """Judge one pair; retain successful in-flight responses even after a stop."""
    if isinstance(max_output_tokens, bool) or not isinstance(max_output_tokens, int) or max_output_tokens < 1:
        raise ValueError("max_output_tokens must be a positive integer.")
    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
        raise ValueError("max_retries must be a nonnegative integer.")
    prompt = PROMPT.format(query=query, passage=passage)
    # A byte bound avoids pretending an unconfirmed local tokenizer is exact.
    estimated_tokens = len(prompt.encode("utf-8")) + max_output_tokens + 128
    for attempt in range(max_retries + 1):
        if stop_event.is_set():
            raise CancelledError("Stopped before an API request.")
        limiter.acquire(estimated_tokens, stop_event)
        if stop_event.is_set():
            raise CancelledError("Stopped before an API request.")
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                reasoning_effort="none",
                max_completion_tokens=max_output_tokens,
            )
        except Exception as error:
            if attempt >= max_retries or not _api_retryable(error):
                raise
            base_delay = min(60.0, 2.0 ** min(attempt, 6))
            retry_after = _api_retry_after(error)
            delay = max(base_delay, retry_after if retry_after is not None else 0.0)
            _api_wait(delay + random.uniform(0.0, min(1.0, base_delay / 4.0)), stop_event)
            continue
        tokens, request_id = _api_response_metadata(response)
        choices = getattr(response, "choices", None)
        if not choices or len(choices) != 1:
            serialize = getattr(response, "model_dump_json", None)
            rawresponse = serialize() if callable(serialize) else repr(response)
            raise InvalidJudgment(
                "The model must return exactly one choice.", rawresponse,
                tokens=tokens, request_id=request_id,
            )
        choice = choices[0]
        message = getattr(choice, "message", None)
        content = getattr(message, "content", None)
        refusal = getattr(message, "refusal", None)
        rawresponse = content if isinstance(content, str) else str(refusal or "")
        if refusal or getattr(choice, "finish_reason", None) != "stop":
            raise InvalidJudgment(
                "The model refused or did not finish its judgment.", rawresponse,
                tokens=tokens, request_id=request_id,
            )
        grade = _parse_relevance_grade(rawresponse)
        if grade is None:
            raise InvalidJudgment(
                GRADE_FORMAT_ERROR,
                rawresponse, tokens=tokens, request_id=request_id,
            )
        return Judgment(grade, rawresponse, tokens, request_id)
# END API WORKER


def file_identity(path):
    path = Path(path).resolve()
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def iter_candidates(path, *, start_index=0, start_offset=0, previous_comma=False):
    """Stream the project's one-object-per-line JSON array, optionally at a checkpoint."""
    decoder = json.JSONDecoder()
    opened, closed = start_offset > 0, False
    have_rows, comma = start_index > 0, previous_comma
    row_id = start_index
    with Path(path).open("rb") as source:
        source.seek(start_offset)
        while line := source.readline():
            text = line.decode("utf-8-sig" if source.tell() == len(line) else "utf-8").strip()
            if not text:
                continue
            if closed:
                raise ValueError("Content after the candidate JSON array.")
            if not opened:
                if text not in ("[", "[]"):
                    raise ValueError("Expected the JSON array produced by search_sem_lex.py, one object per line.")
                opened, closed = True, text == "[]"
                continue
            if text == "]":
                if have_rows and comma:
                    raise ValueError("Trailing comma in the candidate JSON array.")
                closed = True
                continue
            if have_rows and not comma:
                raise ValueError(f"Missing comma before candidate {row_id}.")
            record, end = decoder.raw_decode(text)
            suffix = text[end:].strip()
            if suffix not in ("", ",") or not isinstance(record, dict) or record.keys() != FIELDS:
                raise ValueError(f"Invalid candidate schema at row {row_id}.")
            for field in ("query_id", "passage_id"):
                value = record[field]
                if not isinstance(value, str) or not value.isascii() or not value.isdigit():
                    raise ValueError(f"Invalid {field} at row {row_id}.")
            for field in ("lexical_score", "semantic_score"):
                value = record[field]
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError(f"Invalid {field} at row {row_id}.")
            have_rows, comma = True, suffix == ","
            yield Candidate(row_id, source.tell(), record, text[:end], comma)
            row_id += 1
    if not opened or not closed:
        raise ValueError("Incomplete candidate JSON array.")


def load_queries(path):
    queries = {}
    with Path(path).open("r", encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, start=1):
            parts = line.rstrip("\r\n").split("\t", 1)
            if len(parts) != 2 or not parts[0].isascii() or not parts[0].isdigit() or not parts[1].strip():
                raise ValueError(f"Invalid query at TSV line {line_number}.")
            if parts[0] in queries:
                raise ValueError(f"Duplicate query ID {parts[0]}.")
            queries[parts[0]] = parts[1]
    return queries


class CorpusLookup:
    """Binary byte offsets plus read-only mmap; validates the standard 0..N-1 IDs."""

    def __init__(self, path):
        self.file = Path(path).open("rb")
        self.mapping = None
        try:
            self.offsets = array("Q", [0])
            for expected_id, line in enumerate(self.file):
                separator = line.find(b"\t")
                if separator < 1 or int(line[:separator]) != expected_id:
                    raise ValueError(f"Expected standard MS MARCO passage ID {expected_id}; corpus IDs must be sequential from 0.")
                self.offsets.append(self.offsets[-1] + len(line))
                if (expected_id + 1) % 2_000_000 == 0:
                    LOGGER.info("Mapped offsets for %s passages", f"{expected_id + 1:,}")
            if len(self.offsets) == 1:
                raise ValueError("Passage corpus is empty.")
            self.mapping = mmap.mmap(self.file.fileno(), 0, access=mmap.ACCESS_READ)
            if self.offsets[-1] != len(self.mapping):
                raise ValueError("The passage corpus changed while its offsets were being built.")
        except BaseException:
            self.close()
            raise

    def get(self, passage_id):
        row = int(passage_id)
        if row < 0 or row + 1 >= len(self.offsets):
            raise ValueError(f"Passage ID {passage_id} is absent from the corpus.")
        line = self.mapping[self.offsets[row]:self.offsets[row + 1]]
        identifier, _, text = line.partition(b"\t")
        if int(identifier) != row:
            raise ValueError(f"Passage ID mismatch for {passage_id}.")
        return text.decode("utf-8").rstrip("\r\n")

    def close(self):
        if self.mapping is not None:
            self.mapping.close()
            self.mapping = None
        self.file.close()


class Checkpoint:
    """Durable grades and raw answers, keyed by stable input row ordinal."""

    def __init__(self, path, identity, *, resume=False):
        path = Path(path).resolve()
        if resume and not path.is_file():
            raise FileNotFoundError(f"Cannot resume: checkpoint not found: {path}")
        if path.exists() and not resume:
            raise FileExistsError(f"Checkpoint exists: {path}. Use --resume to reuse saved grades.")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = (sqlite3.connect(path.as_uri() + "?mode=rw", uri=True)
                           if resume else sqlite3.connect(path))
        try:
            encoded = json.dumps(identity, sort_keys=True)
            if resume:
                stored = self.get_meta("identity")
                columns = [row[1] for row in self.connection.execute("PRAGMA table_info(judgments)")]
                if stored is None or columns != ["row_id", "candidate", "grade", "response", "tokens", "request_id", "error"]:
                    raise ValueError("This is not a recognized labeling checkpoint.")
                if stored != encoded:
                    raise ValueError("Checkpoint input files, model, prompt, or generation settings differ from this run.")
            self.connection.execute("PRAGMA journal_mode=WAL")
            self.connection.execute("PRAGMA synchronous=FULL")
            self.connection.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            self.connection.execute("""CREATE TABLE IF NOT EXISTS judgments (
                row_id INTEGER PRIMARY KEY, candidate TEXT NOT NULL,
                grade INTEGER CHECK(grade BETWEEN 0 AND 3), response TEXT,
                tokens INTEGER NOT NULL DEFAULT 0, request_id TEXT, error TEXT)""")
            stored = self.get_meta("identity")
            if stored is not None and stored != encoded:
                raise ValueError("Checkpoint input files, model, prompt, or generation settings differ from this run.")
            if stored is None:
                self.set_meta("identity", encoded)
                self.connection.commit()
            self.counts = Counter(dict(self.connection.execute(
                "SELECT grade, COUNT(*) FROM judgments WHERE grade IS NOT NULL GROUP BY grade")))
        except BaseException:
            self.close()
            raise

    def get_meta(self, key, default=None):
        row = self.connection.execute("SELECT value FROM metadata WHERE key=?", (key,)).fetchone()
        return default if row is None else row[0]

    def set_meta(self, key, value):
        self.connection.execute("INSERT INTO metadata VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, str(value)))

    def cursor(self):
        return (int(self.get_meta("next_index", "0")), int(self.get_meta("offset", "0")),
                self.get_meta("comma", "0") == "1")

    def advance(self, candidate):
        self.set_meta("next_index", candidate.row_id + 1)
        self.set_meta("offset", candidate.end_offset)
        self.set_meta("comma", int(candidate.has_comma))
        self.connection.commit()

    def cached(self, batch):
        saved = {row_id: (raw, grade, response, error, tokens, request_id)
                 for row_id, raw, grade, response, error, tokens, request_id in self.connection.execute(
            "SELECT row_id,candidate,grade,response,error,tokens,request_id FROM judgments WHERE row_id>=? AND row_id<=?",
            (batch[0].row_id, batch[-1].row_id))}
        complete = set()
        for candidate in batch:
            previous = saved.get(candidate.row_id)
            if previous is not None:
                if previous[0] != candidate.raw:
                    raise ValueError(f"Candidate {candidate.row_id} differs from its checkpoint.")
                if previous[1] is not None:
                    complete.add(candidate.row_id)
                elif previous[3] == GRADE_FORMAT_ERROR:
                    # This error is raised only after the completed/non-refused
                    # response checks. Reuse its saved text instead of paying
                    # to request the same judgment again after a parser fix.
                    recovered = _parse_relevance_grade(previous[2])
                    if recovered is not None:
                        self.save(candidate, Judgment(recovered, previous[2], previous[4], previous[5]))
                        complete.add(candidate.row_id)
                        LOGGER.info("Recovered checkpointed grade for row %s (query %s, passage %s)",
                                    candidate.row_id, candidate.record["query_id"], candidate.record["passage_id"])
        return complete

    def save(self, candidate, judgment=None, error=None):
        grade = judgment.grade if judgment is not None else None
        response = judgment.response if judgment is not None else getattr(error, "response_text", "")
        changed = self.connection.execute("""INSERT INTO judgments VALUES (?,?,?,?,?,?,?)
            ON CONFLICT(row_id) DO UPDATE SET grade=excluded.grade, response=excluded.response,
            tokens=excluded.tokens, request_id=excluded.request_id, error=excluded.error
            WHERE judgments.grade IS NULL""",
            (candidate.row_id, candidate.raw, grade, response,
             judgment.tokens if judgment is not None else getattr(error, "tokens", 0),
             judgment.request_id if judgment is not None else getattr(error, "request_id", ""),
             str(error) if error is not None else None)).rowcount
        self.connection.commit()
        if grade is not None and changed:
            self.counts[grade] += 1

    def close(self):
        self.connection.close()


def export_labels(checkpoint, output_path):
    output_path = Path(output_path)
    temporary = output_path.with_name(output_path.name + ".tmp")
    if output_path.exists() or temporary.exists():
        raise FileExistsError(f"Output or temporary output exists: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with temporary.open("x", encoding="utf-8", newline="\n") as destination:
        destination.write("[\n")
        for raw, grade in checkpoint.connection.execute(
                "SELECT candidate,grade FROM judgments WHERE grade IS NOT NULL ORDER BY row_id"):
            if count:
                destination.write(",\n")
            destination.write(raw[:-1] + ', "relevance_score": ' + str(grade) + "}")
            count += 1
        destination.write("\n]\n")
    if output_path.exists():
        raise FileExistsError(f"Output appeared during export: {output_path}")
    temporary.rename(output_path)
    return count


def process_batch(batch, queries, corpus, checkpoint, executor, *, client, model,
                  limiter, max_output_tokens, max_retries, stop_event):
    cached = checkpoint.cached(batch)
    # Resolve every ID before issuing any request for this batch.
    work = []
    for candidate in batch:
        if candidate.row_id in cached:
            continue
        query_id = candidate.record["query_id"]
        if query_id not in queries:
            raise ValueError(f"Query {query_id} is absent from the query TSV.")
        work.append((candidate, queries[query_id], corpus.get(candidate.record["passage_id"])))
    futures = {}
    failure = None

    def receive(future):
        nonlocal failure
        if future.cancelled():
            return
        candidate = futures[future]
        try:
            judgment = future.result()
        except CancelledError:
            return
        except Exception as error:
            checkpoint.save(candidate, error=error)
            if failure is None:
                failure = error
            stop_event.set()
            for pending in futures:
                pending.cancel()
        else:
            checkpoint.save(candidate, judgment)

    received = set()
    try:
        for candidate, query, passage in work:
            future = executor.submit(judge_pair, candidate, query, passage, client=client, model=model,
                                     limiter=limiter, stop_event=stop_event,
                                     max_output_tokens=max_output_tokens, max_retries=max_retries)
            futures[future] = candidate
        for future in as_completed(futures):
            receive(future)
            received.add(future)
    except BaseException:
        stop_event.set()
        for future in futures:
            future.cancel()
        # Preserve responses already paid for, including ones finishing while stopping.
        for future in as_completed(futures):
            if future not in received:
                receive(future)
        raise
    if failure is not None:
        raise RuntimeError(f"Labeling stopped; completed grades are checkpointed. Fix the error and use --resume. {failure}") from failure
    checkpoint.advance(batch[-1])


def run_labeling(args, *, client=None):
    paths = [Path(args.input).resolve(), Path(args.queries).resolve(), Path(args.corpus).resolve()]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    if min(args.workers, args.batch_size, args.rpm, args.tpm, args.max_output_tokens, args.timeout) <= 0 or args.max_retries < 0:
        raise ValueError("Workers, batch size, limits, timeout and output tokens must be positive; retries cannot be negative.")
    if args.target_negatives is not None and args.target_negatives < 1:
        raise ValueError("--target-negatives must be positive.")
    if args.max_pairs is not None and args.max_pairs < 1:
        raise ValueError("--max-pairs must be positive.")
    output = Path(args.output).resolve()
    checkpoint_path = Path(args.checkpoint or (str(output) + ".checkpoint.sqlite3")).resolve()
    temporary = output.with_name(output.name + ".tmp")
    if len(set(paths + [output, checkpoint_path, temporary])) != 6:
        raise ValueError("Source, output, checkpoint and temporary paths must all differ.")
    if output.exists() or temporary.exists():
        raise FileExistsError(f"Output or temporary output exists: {output}")
    if args.model.startswith("gpt-3.5-turbo"):
        raise ValueError("GPT-3.5 Turbo has been shut down. Select an available model with --model.")
    if not args.dry_run and client is None and not os.environ.get("OPENAI_API_KEY"):
        raise ValueError("Set OPENAI_API_KEY in the terminal before running the labeling job.")
    identity = {"schema_version": 1, "files": [file_identity(path) for path in paths],
                "model": args.model, "prompt_sha256": hashlib.sha256(PROMPT.encode("utf-8")).hexdigest(),
                "max_output_tokens": args.max_output_tokens, "reasoning_effort": "none"}
    queries = load_queries(paths[1])
    with closing(CorpusLookup(paths[2])) as corpus:
        if args.dry_run:
            with closing(iter_candidates(paths[0])) as records:
                checked = 0
                for candidate in records:
                    if candidate.record["query_id"] not in queries:
                        raise ValueError(f"Missing query {candidate.record['query_id']}.")
                    PROMPT.format(query=queries[candidate.record["query_id"]],
                                  passage=corpus.get(candidate.record["passage_id"]))
                    checked += 1
                    if checked >= min(args.batch_size, args.max_pairs or args.batch_size):
                        break
            LOGGER.info("Dry run: resolved %s pairs; no API requests or output files created.", checked)
            return {"dry_run": True, "checked": checked}
        owned_client = client is None
        if owned_client:
            from openai import OpenAI
            client = OpenAI(timeout=args.timeout, max_retries=0)
        try:
            with closing(Checkpoint(checkpoint_path, identity, resume=args.resume)) as checkpoint:
                start_index, start_offset, comma = checkpoint.cursor()
                largest_saved = checkpoint.connection.execute("SELECT MAX(row_id) FROM judgments WHERE grade IS NOT NULL").fetchone()[0]
                if args.max_pairs is not None and largest_saved is not None and largest_saved >= args.max_pairs:
                    raise ValueError("The checkpoint already contains labels beyond --max-pairs; use a larger limit.")
                negatives = checkpoint.counts[0] + checkpoint.counts[1]
                if args.target_negatives is not None and negatives > args.target_negatives:
                    raise ValueError("Checkpoint already exceeds this negative target; existing grades will not be discarded.")
                stop_event = threading.Event()
                limiter = RateLimiter(args.rpm, args.tpm)
                started = time.monotonic()
                with closing(iter_candidates(paths[0], start_index=start_index,
                                             start_offset=start_offset, previous_comma=comma)) as records:
                    with ThreadPoolExecutor(max_workers=args.workers) as executor:
                        while True:
                            limit = args.batch_size
                            if args.max_pairs is not None:
                                limit = min(limit, args.max_pairs - start_index)
                            if args.target_negatives is not None:
                                limit = min(limit, args.target_negatives - negatives)
                            if limit <= 0:
                                break
                            batch = []
                            for _ in range(limit):
                                try:
                                    batch.append(next(records))
                                except StopIteration:
                                    break
                            if not batch:
                                break
                            if [file_identity(path) for path in paths] != identity["files"]:
                                raise RuntimeError("An input file changed during the run.")
                            process_batch(batch, queries, corpus, checkpoint, executor, client=client,
                                          model=args.model, limiter=limiter, max_output_tokens=args.max_output_tokens,
                                          max_retries=args.max_retries, stop_event=stop_event)
                            start_index = batch[-1].row_id + 1
                            negatives = checkpoint.counts[0] + checkpoint.counts[1]
                            LOGGER.info("%s graded | %s negatives (0/1) | grades %s | %.1f min this session",
                                        f"{sum(checkpoint.counts.values()):,}", f"{negatives:,}",
                                        dict(sorted(checkpoint.counts.items())), (time.monotonic() - started) / 60)
                count = export_labels(checkpoint, output)
                reached = args.target_negatives is None or negatives >= args.target_negatives
                if not reached:
                    LOGGER.warning("The input/--max-pairs limit was reached with %s negatives, below the target %s.", negatives, args.target_negatives)
                LOGGER.info("Saved %s graded pairs to %s; checkpoint: %s", f"{count:,}", output, checkpoint_path)
                return {"pairs": count, "negatives": negatives, "target_reached": reached,
                        "output": str(output), "checkpoint": str(checkpoint_path)}
        finally:
            if owned_client:
                client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--queries", type=Path, default=DEFAULT_QUERIES)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "output" / "msmarco-relevance-graded.json")
    parser.add_argument("--checkpoint", type=Path, help="SQLite journal; defaults to OUTPUT.checkpoint.sqlite3.")
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--all-pairs", action="store_true", help="Grade every input pair.")
    scope.add_argument("--target-negatives", type=int, help="Stop at exactly N grades 0/1; output includes every judged pair.")
    parser.add_argument("--model", default="gpt-6-luna")
    parser.add_argument("--workers", type=int, default=64, help="Maximum concurrent requests, bounded by RPM/TPM.")
    parser.add_argument("--batch-size", type=int, default=256, help="Maximum input pairs held/scheduled per batch.")
    parser.add_argument("--rpm", type=int, default=300, help="Request budget per minute; set within your project limits.")
    parser.add_argument("--tpm", type=int, default=300000, help="Conservative token budget per minute; set within project limits.")
    parser.add_argument("--max-output-tokens", type=int, default=256)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--max-pairs", type=int, help="Optional cap on input pairs, useful for a pilot.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Resolve the first batch locally without calling OpenAI or writing output.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        run_labeling(args)
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted. Completed responses are checkpointed; use --resume.\n")
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
