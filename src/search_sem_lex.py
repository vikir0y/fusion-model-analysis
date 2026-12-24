"""Build scored BM25/dense candidate unions for every development query.

Default: top 1,000 BM25 + top 1,000 FlatIP hits, streamed to
output/dev-flat-k1000.json. Use --dense-index hnsw for the
approximate retriever, or --max-queries 1 for an explicitly limited smoke run.
One JSON array stores all candidates; each entry has query_id, passage_id,
lexical_score, and semantic_score.
The two score fields are TMM-normalized over that query's completed union.
Use --no-normalize to keep raw BM25 and cosine scores instead; the default
output then becomes output/dev-flat-unnorm-k1000.json for FlatIP with k=1000.

Queries use the same normalized FP32 MiniLM embeddings as the stored corpus.
Only missing scores are backfilled; no passages are re-encoded and no index is
modified. Raw BM25 retrieval scores include Pyserini's rounding/tie adjustments;
pair scores use its IndexReader API with the same configured BM25 similarity.
TMM uses theoretical minima of 0 for BM25 and -1 for cosine; either retriever
independently returns all-zero normalized scores when its denominator is zero.
See DOC.md for the complete project workflow and runtime requirements.
"""

import argparse
import ctypes
import json
import logging
import math
import time
from itertools import islice
from pathlib import Path

import faiss
import faiss.contrib.torch_utils  # CPU tensor search and reconstruction support.
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QUERIES = PROJECT_ROOT / "msmarco-dataset" / "queries" / "queries.dev.tsv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output"
INDEX_PATHS = {
    "flat": PROJECT_ROOT / "indexes" / "msmarco-flat-ip.faiss",
    "hnsw": PROJECT_ROOT / "indexes" / "msmarco-hnsw32-ip.faiss",
}
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
LOGGER = logging.getLogger(__name__)


def read_queries(path):
    """Yield every unique query ID and its text from the two-column TSV."""
    seen = set()
    with Path(path).open("r", encoding="utf-8") as source:
        for number, line in enumerate(source, start=1):
            fields = line.rstrip("\r\n").split("\t", 1)
            if len(fields) != 2 or not fields[0] or not fields[1].strip():
                raise ValueError(f"Invalid query record at line {number} of {path}.")
            query_id, query = fields
            if query_id in seen:
                raise ValueError(f"Duplicate query ID {query_id!r} at line {number}.")
            seen.add(query_id)
            yield query_id, query


def passage_id(value):
    """Canonicalize numeric MS MARCO IDs so both retrievers share union keys."""
    value = int(value)
    if value < 0:
        raise ValueError(f"Invalid passage ID: {value}")
    return str(value)


class DenseVectors:
    """Resolve external IDs and reconstruct from either existing FAISS index."""

    def __init__(self, index):
        if index.d != 384 or index.metric_type != faiss.METRIC_INNER_PRODUCT:
            raise ValueError("Dense index must use 384-dimensional inner products.")
        if index.ntotal <= 0 or not isinstance(index, faiss.IndexIDMap):
            raise ValueError("Expected a nonempty FAISS index with original passage IDs.")
        if index.id_map.size() != index.ntotal:
            raise ValueError("Dense index ID map has an inconsistent size.")
        self.index = index  # Keep native ID/vector storage alive; never mutate it.
        self.base = faiss.downcast_index(index.index)
        if not isinstance(self.base, (faiss.IndexFlatIP, faiss.IndexHNSWFlat)):
            raise ValueError("Expected a FlatIP or HNSWFlat index storing the original FP32 vectors.")
        # Read-only use of a zero-copy view of FAISS's native int64 ID table.
        self._id_buffer = (ctypes.c_int64 * index.ntotal).from_address(int(index.id_map.data()))
        ids = torch.frombuffer(self._id_buffer, dtype=torch.int64)
        self.identity = all(
            torch.equal(ids[start:start + 65536], torch.arange(
                start, min(start + 65536, len(ids)), dtype=torch.int64, device="cpu"))
            for start in range(0, len(ids), 65536)
        )
        self.sorted_ids = self.rows_by_id = None
        if not self.identity:
            self.sorted_ids, self.rows_by_id = torch.sort(ids)
            if self.sorted_ids[0].item() < 0 or (self.sorted_ids[1:] == self.sorted_ids[:-1]).any().item():
                raise ValueError("Dense index passage IDs must be unique and nonnegative.")

    def reconstruct(self, ids):
        keys = torch.tensor([int(pid) for pid in ids], dtype=torch.int64, device="cpu")
        if not len(keys):
            return torch.empty((0, self.index.d), dtype=torch.float32, device="cpu")
        if self.identity:
            valid = (keys >= 0) & (keys < self.index.ntotal)
            rows = keys
        else:
            positions = torch.searchsorted(self.sorted_ids, keys)
            safe_positions = positions.clamp_max(len(self.sorted_ids) - 1)
            valid = (positions < len(self.sorted_ids)) & (self.sorted_ids[safe_positions] == keys)
            rows = self.rows_by_id[safe_positions]
        if not valid.all().item():
            missing = keys[~valid].tolist()
            raise ValueError(f"Passage IDs absent from the dense index: {missing[:10]}")
        rows = rows.contiguous()
        vectors = torch.empty((len(rows), self.index.d), dtype=torch.float32, device="cpu")
        # The ordinary reconstruct_batch wrapper expects NumPy. Its native
        # entry point accepts these validated CPU row IDs and a Torch buffer.
        self.base.reconstruct_batch_c(
            len(rows),
            faiss.cast_integer_to_idx_t_ptr(rows.data_ptr()),
            faiss.cast_integer_to_float_ptr(vectors.data_ptr()),
        )
        return vectors


class CandidatePoolBuilder:
    """Load retrievers once, then retrieve and complete scores per query."""

    def __init__(self, bm25, dense, model, *, device="cuda:0", threads=12, vectors=None,
                 normalize=True):
        self.bm25 = bm25
        self.dense = dense
        self.model = model
        self.device = device
        self.threads = threads
        self.normalize = normalize
        self.vectors = vectors if vectors is not None else DenseVectors(dense)
        self.similarity = bm25.get_similarity()

    def _pool(self, query_id, query, query_vector, lexical_hits, scores, ids):
        """Complete raw union scores, optionally normalizing each with TMM."""
        lexical = {}
        for hit in lexical_hits:
            pid, score = passage_id(hit.docid), float(hit.score)
            lexical[pid] = max(lexical.get(pid, -math.inf), score)
        semantic = {}
        for raw_id, raw_score in zip(ids, scores):
            if int(raw_id) == -1:
                continue
            pid, score = passage_id(raw_id), float(raw_score)
            semantic[pid] = max(semantic.get(pid, -math.inf), score)
        candidates = sorted(lexical.keys() | semantic.keys(), key=int)
        missing_semantic = [pid for pid in candidates if pid not in semantic]
        if missing_semantic:
            stored_vectors = self.vectors.reconstruct(missing_semantic)
            missing_scores = stored_vectors @ query_vector
            semantic.update(zip(missing_semantic, missing_scores.tolist()))

        pool = []
        for pid in candidates:
            lexical_score = lexical.get(pid)
            if lexical_score is None:
                reader = self.bm25.index_reader
                lexical_score = float(reader.compute_query_document_score(pid, query, similarity=self.similarity))
                # A missing Lucene document also scores zero; distinguish it
                # from a valid document that simply has no matching terms.
                if lexical_score == 0.0 and reader.convert_collection_docid_to_internal_docid(pid) == -1:
                    raise ValueError(f"Passage {pid} is absent from the BM25 index.")
            semantic_score = float(semantic[pid])
            if not math.isfinite(float(lexical_score)) or not math.isfinite(semantic_score):
                raise ValueError(f"Non-finite score for passage {pid}.")
            pool.append({
                "query_id": str(query_id),
                "passage_id": pid,
                "lexical_score": float(lexical_score),
                "semantic_score": semantic_score,
            })
        if pool and self.normalize:
            # Compute separate maxima only after every union candidate has
            # both raw scores, including scores backfilled above.
            max_lexical_score = max(row["lexical_score"] for row in pool)
            max_semantic_score = max(row["semantic_score"] for row in pool)
            semantic_denominator = max_semantic_score + 1.0
            for row in pool:
                row["lexical_score"] = (
                    row["lexical_score"] / max_lexical_score
                    if max_lexical_score != 0.0 else 0.0
                )
                row["semantic_score"] = (
                    (row["semantic_score"] + 1.0) / semantic_denominator
                    if semantic_denominator != 0.0 else 0.0
                )
        return pool

    def build_batch(self, queries, k=1000):
        if k < 1:
            raise ValueError("k must be positive.")
        if not queries:
            return
        query_ids, texts = map(list, zip(*queries))
        with torch.inference_mode(), torch.autocast("cuda", enabled=False):
            encoded = self.model.encode(
                texts, device=self.device, batch_size=len(texts), precision="float32",
                convert_to_tensor=True, convert_to_numpy=False,
                normalize_embeddings=True, show_progress_bar=False,
            ).detach().to(device="cpu", dtype=torch.float32).contiguous()
        if encoded.shape != (len(queries), 384) or not torch.isfinite(encoded).all().item():
            raise ValueError("The query encoder returned invalid 384-dimensional vectors.")
        lexical_hits = self.bm25.batch_search(texts, query_ids, k=k, threads=self.threads)
        semantic_scores, semantic_ids = self.dense.search(encoded, k)
        for row, (query_id, query) in enumerate(queries):
            try:
                yield query_id, self._pool(
                    query_id, query, encoded[row], lexical_hits.get(query_id, []),
                    semantic_scores[row], semantic_ids[row],
                )
            except (RuntimeError, ValueError, OverflowError) as error:
                raise RuntimeError(f"Query {query_id}: {error}") from error

    def build_candidate_pool(self, query_id, query, k=1000):
        """Convenience API for one query, reusing the loaded retrievers."""
        return next(self.build_batch([(str(query_id), query)], k=k))[1]


def generate_candidate_pools(builder, queries_path, output_path, *, k=1000,
                             query_batch_size=32, max_queries=None):
    """Stream all query pools into one JSON array, then publish the completed file."""
    if k < 1 or query_batch_size < 1 or (max_queries is not None and max_queries < 1):
        raise ValueError("k, query_batch_size, and max_queries must be positive.")
    queries_path = Path(queries_path).expanduser().resolve()
    output_path = Path(output_path).expanduser().resolve()
    temporary = output_path.with_name(output_path.name + ".tmp")
    if not queries_path.is_file():
        raise FileNotFoundError(f"Query file not found: {queries_path}")
    if output_path.exists() or temporary.exists():
        raise FileExistsError(f"Candidate output or temporary file already exists: {output_path}")
    queries = read_queries(queries_path)
    if max_queries is not None:
        queries = islice(queries, max_queries)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    processed = total_rows = 0
    started = time.monotonic()
    with temporary.open("x", encoding="utf-8", newline="\n") as destination:
        destination.write("[\n")
        first_record = True
        while batch := list(islice(queries, query_batch_size)):
            for query_id, pool in builder.build_batch(batch, k=k):
                for record in pool:
                    serialized = json.dumps(record, allow_nan=False)
                    if not first_record:
                        destination.write(",\n")
                    destination.write(serialized)
                    first_record = False
                processed += 1
                total_rows += len(pool)
                destination.flush()
                LOGGER.info("Query %s: %s candidates | %s queries, %s rows | %.1f min",
                            query_id, len(pool), processed, total_rows,
                            (time.monotonic() - started) / 60)
        destination.write("\n]\n")
    if output_path.exists():
        raise FileExistsError(f"Output appeared during generation: {output_path}")
    temporary.replace(output_path)
    LOGGER.info("Saved %s rows for %s queries to %s", total_rows, processed, output_path)
    return {"queries": processed, "rows": total_rows, "output": output_path}


def load_bm25(index_path=None):
    """Use the project's configured searcher, or the same BM25 on a local index."""
    if index_path is not None:
        from pyserini.search.lucene import LuceneSearcher
        searcher = LuceneSearcher(str(Path(index_path).expanduser().resolve()))
        searcher.set_bm25(k1=0.9, b=0.4)
        return searcher
    if __package__:
        from .bm25_index_msmarco import bm25_searcher
    else:
        from bm25_index_msmarco import bm25_searcher
    return bm25_searcher


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=Path, default=DEFAULT_QUERIES)
    parser.add_argument("--dense-index", choices=("flat", "hnsw"), default="flat")
    parser.add_argument("--index-path", type=Path, help="Override the selected FAISS index path.")
    parser.add_argument("--bm25-index", type=Path, help="Existing local Lucene index; otherwise use the project prebuilt index.")
    parser.add_argument("--output", type=Path, help="JSON destination; default: output/dev-<dense-index>[-unnorm]-k<k>.json.")
    parser.add_argument("--no-normalize", action="store_false", dest="normalize",
                        help="Keep raw BM25 and cosine scores; add -unnorm to the default output filename.")
    parser.add_argument("--k", type=int, default=1000)
    parser.add_argument("--query-batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--device", default="cuda:0", help="Query encoder device, e.g. cuda:0 or cpu.")
    parser.add_argument("--ef-search", type=int, default=1000, help="HNSW search exploration; at least k is used.")
    parser.add_argument("--max-queries", type=int, help="Explicitly limit the run; omitted means all queries.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    previous_faiss_threads = faiss.omp_get_max_threads()
    previous_torch_threads = torch.get_num_threads()
    try:
        if min(args.k, args.query_batch_size, args.threads, args.ef_search) < 1:
            raise ValueError("k, query-batch-size, threads, and ef-search must be positive.")
        if args.max_queries is not None and args.max_queries < 1:
            raise ValueError("max-queries must be positive.")
        if not args.queries.is_file():
            raise FileNotFoundError(f"Query file not found: {args.queries}")
        index_path = args.index_path or INDEX_PATHS[args.dense_index]
        if not index_path.is_file():
            raise FileNotFoundError(f"Dense index not found: {index_path}")
        score_suffix = "" if args.normalize else "-unnorm"
        output = args.output or DEFAULT_OUTPUT_DIR / f"dev-{args.dense_index}{score_suffix}-k{args.k}.json"
        output = output.expanduser().resolve()
        if output.exists() or output.with_name(output.name + ".tmp").exists():
            raise FileExistsError(f"Candidate output or temporary file already exists: {output}")
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; use CUDA-enabled PyTorch or select --device cpu.")
        faiss.omp_set_num_threads(args.threads)
        torch.set_num_threads(args.threads)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

        LOGGER.info("Loading %s dense index: %s", args.dense_index, index_path)
        dense = faiss.read_index(str(index_path))
        base = faiss.downcast_index(dense.index) if isinstance(dense, faiss.IndexIDMap) else dense
        expected_type = faiss.IndexFlatIP if args.dense_index == "flat" else faiss.IndexHNSWFlat
        if not isinstance(base, expected_type):
            raise ValueError(f"Index type does not match --dense-index {args.dense_index}.")
        if isinstance(base, faiss.IndexHNSW):
            base.hnsw.efSearch = max(args.k, args.ef_search)
        vectors = DenseVectors(dense)
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(MODEL_NAME, device=str(device)).float().eval()
        if model.get_embedding_dimension() != dense.d:
            raise ValueError("Query model and dense index dimensions differ.")
        LOGGER.info("Loading BM25 (first prebuilt use may download the index).")
        bm25 = load_bm25(args.bm25_index)
        if bm25.num_docs != dense.ntotal:
            raise ValueError("BM25 and dense indexes have different passage counts.")
        builder = CandidatePoolBuilder(bm25, dense, model, device=str(device),
                                       threads=args.threads, vectors=vectors,
                                       normalize=args.normalize)
        generate_candidate_pools(builder, args.queries, output, k=args.k,
                                 query_batch_size=args.query_batch_size,
                                 max_queries=args.max_queries)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")
    finally:
        faiss.omp_set_num_threads(previous_faiss_threads)
        torch.set_num_threads(previous_torch_threads)


if __name__ == "__main__":
    main()
