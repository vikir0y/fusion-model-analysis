# analysis-fusion-models

MS MARCO passage retrieval with BM25 and dense embeddings. The current pipeline generates normalized, 384-dimensional FP32 embeddings on an NVIDIA RTX 4080, saves them as reusable PyTorch shards, builds CPU FAISS indexes, and exports lexical/semantic candidate pools for the development queries.

```text
collection.tsv -> GPU embeddings -> .pt shards + manifest -> CPU FlatIP or HNSW index
queries.dev.tsv -> BM25 top-k + dense top-k -> deduplicated candidates with both scores
```

The corpus, queries, qrels, completed embeddings, and existing indexes are inputs to later stages. Candidate generation reads them without rebuilding or modifying them.

## Project history and completed artifacts

| Date | Commit | Change |
|---|---|---|
| 2026-12-11 | `feab850` | Initial Pyserini/BM25 setup. |
| 2026-12-14 | `2b45a24` | GPU embedding pipeline, CPU HNSW builder, and completed-job logs. |
| 2026-12-14 | `dd316e8` | Added the tested dependency versions and setup instructions. |
| 2026-12-14 | `79f446a` | Excluded the local dataset from Git. |
| 2026-12-15 | `2774921` | Added and completed exact FlatIP indexing. |

The existing embedding manifest records **8,841,823 passages in 135 shards**, with batch size 1,024, FP32 vectors, normalization enabled, and the RTX 4080. The last shard contains 59,999 passages. Completed-job logs are stored in `logs/`.

| Artifact | Location | Size |
|---|---|---|
| Embedding shards and metadata | `embeddings/msmarco-minilm-l6-v2-fp32/` | Approximately 13.65 GB including passage IDs |
| Exact FlatIP index | `indexes/msmarco-flat-ip.faiss` | 13,651,774,802 bytes |
| Approximate HNSW index | `indexes/msmarco-hnsw32-ip.faiss` | 16,057,891,835 bytes |

These figures describe the current local artifacts, rather than a runtime estimate for future runs. Skip completed stages unless rebuilding into a new output location.

## Repository layout

```text
requirements.txt
src/
  bm25_index_msmarco.py       Importable BM25 searcher
  msmarco_embedding.py        GPU embedding and persistent shard generation
  dense_sem_index.py          CPU HNSW/FlatIP index construction
  search_sem_lex.py           Development-query candidate-pool export
msmarco-dataset/
  collection/collection.tsv
  queries/queries.train.tsv
  queries/queries.dev.tsv
  queries/queries.eval.tsv
  qrels.dev.tsv
embeddings/msmarco-minilm-l6-v2-fp32/
  manifest.json
  shard-00000.pt
  ...
indexes/
  msmarco-flat-ip.faiss
  msmarco-hnsw32-ip.faiss
output/
  dev-flat-k1000.json
  dev-hnsw-k1000.json
logs/
```

The current embedding entry point is `src/msmarco_embedding.py`. Earlier versions of the project used the filename `dense_index_msmarco.py`.

Git ignores `.venv/`, `embeddings/`, `indexes/`, `output/`, and `msmarco-dataset/`. The repository tracks source code, requirements, and the existing job logs.

## Tested environment and installation

The current workflow runs in **native Windows**, with GPU embedding and CPU FAISS indexing/search. WSL and GPU FAISS are optional alternatives to the current setup.

| Component | Tested version/configuration |
|---|---|
| Python | 3.12.10, Windows x64 |
| GPU | NVIDIA GeForce RTX 4080, approximately 16 GB VRAM |
| NVIDIA driver | 610.88 |
| PyTorch | `2.15.0+cu132`, CUDA 13.2 runtime |
| Sentence Transformers | `6.3.0` |
| Transformers | `5.27.0` |
| FAISS | `faiss-cpu==1.16.1` |
| Pyserini | `2.5.0` |
| NumPy backend dependency | `2.5.5` |
| Java | JDK 21 for Pyserini/Lucene |
| System RAM | Tested machine: 64 GB |

The embedding code uses PyTorch tensors; NumPy remains a dependency of the installed numerical/search libraries. The PyTorch wheel supplies its CUDA runtime, so these scripts do not require a separate system CUDA toolkit. A compatible NVIDIA driver is required.

Run the following separately in **Windows PowerShell**, from the project root. If the working `.venv` already exists, skip its creation.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available())"
java -version
```

Expect the CUDA-enabled PyTorch build and `True` for CUDA availability. Configure `JAVA_HOME` to the JDK 21 installation and include its `bin` directory in `PATH`. Java and the NVIDIA driver are external prerequisites, not pip packages. `requirements.txt` pins the main package stack, rather than every transitive dependency.

In VS Code, select **Python: Select Interpreter -> .venv\Scripts\python.exe**. The commands below use that interpreter directly, so activation is optional. A Linux/WSL environment requires its own Linux Python installation and virtual environment.

## Input data

All TSV files are tab-separated and have no header.

| File | Columns |
|---|---|
| `collection/collection.tsv` | `passage_id<TAB>passage_text` |
| `queries/queries.*.tsv` | `query_id<TAB>query_text` |
| `qrels.dev.tsv` | `query_id<TAB>0<TAB>passage_id<TAB>relevance` |

The corpus uses integer passage IDs. The embedding script splits each row at its first tab, retains the original ID, and raises an error for an invalid ID or missing tab.

The local development query file has **101,093 rows with 101,093 distinct query IDs**. Candidate generation uses every development query by default. It does not restrict queries to those represented in qrels.

The candidate query reader rejects malformed rows, empty query fields, and repeated query IDs in a custom input file.

The local development qrels file has **59,273 relevance judgments for 55,578 distinct query IDs**. Its second column is the unused `0` placeholder; every relevance label in this file is `1`, indicating a relevant passage. Several rows can refer to the same query because multiple passages may be relevant. Missing query/passage pairs are not explicit negative judgments.

## Stage 1: generate GPU embeddings

The encoder is `sentence-transformers/all-MiniLM-L6-v2`. It produces normalized vectors with 384 dimensions. The model uses its default **256-token maximum**, so longer passages are truncated.

The script requires CUDA, uses FP32 model computation and output, and disables TF32/autocast. Its default batch size is **1,024**, with accepted values from 512 through 2,048. On CUDA out-of-memory, it retries the same passages with smaller microbatches down to 512, then fails if they still cannot fit.

The following commands start a full embedding job; skip them when the completed shards already exist.

```powershell
New-Item -ItemType Directory -Force -Path logs | Out-Null
$embeddingLog = "logs\embedding-$(Get-Date -Format 'yyyyMMdd-HHmmss').log"
.\.venv\Scripts\python.exe -u src\msmarco_embedding.py --batch-size 1024 2>&1 | Tee-Object -FilePath $embeddingLog
```

Useful options:

```powershell
.\.venv\Scripts\python.exe src\msmarco_embedding.py --help
.\.venv\Scripts\python.exe src\msmarco_embedding.py --corpus "D:\path\collection.tsv" --output-dir "D:\SSD\msmarco-fp32" --batch-size 1024 --shard-size 65536
```

Choose `--output-dir` on the persistent SSD that should retain the embeddings. The default is `embeddings/msmarco-minilm-l6-v2-fp32/`. Embeddings move from GPU to bounded CPU buffers before writing to SSD; the script does not hold the complete corpus in VRAM.

Each `shard-*.pt` is a dictionary containing aligned tensors:

| Key | Tensor |
|---|---|
| `embeddings` | `torch.float32`, shape `[N, 384]` |
| `passage_ids` | `torch.int64`, shape `[N]` |

`manifest.json` records model, normalization, token limit, requested/effective batch sizes, shard order and row offsets, total passages, and `complete`. Later indexing requires `complete: true`.

Load a saved shard independently when needed:

```python
import torch

shard = torch.load(
    "embeddings/msmarco-minilm-l6-v2-fp32/shard-00000.pt",
    map_location="cpu",
    weights_only=True,
    mmap=True,
)
vectors = shard["embeddings"]
passage_ids = shard["passage_ids"]
```

For the full corpus, raw FP32 vectors plus int64 IDs require approximately 13.65 GB before model caches and filesystem overhead. Allow additional free space for indexes and candidate output.

## Stage 2: build a CPU dense index

Both index types consume the existing completed tensor shards and retain original passage IDs. Index construction uses system RAM and CPU threads; it does not regenerate embeddings or require a GPU.

| Index | Constructor | Retrieval |
|---|---|---|
| FlatIP | `IndexIDMap2(IndexFlatIP(384))` | Exhaustive inner-product search; original IDs support direct reconstruction |
| HNSW | `IndexIDMap(IndexHNSWFlat(384, 32, METRIC_INNER_PRODUCT))` | Approximate graph search; original IDs map to internal vector positions |

Vectors are normalized, so their inner products represent cosine similarity. FlatIP performs exhaustive comparisons; HNSW trades retrieval recall for speed. HNSW defaults are `M=32`, `efConstruction=200`, and stored `efSearch=128`.

To build FlatIP explicitly:

```powershell
$flatLog = "logs\flat-ip-indexing-$(Get-Date -Format 'yyyyMMdd-HHmmss').log"
.\.venv\Scripts\python.exe -u src\dense_sem_index.py --index-type flat --threads 12 2>&1 | Tee-Object -FilePath $flatLog
```

To build HNSW explicitly:

```powershell
$hnswLog = "logs\hnsw-indexing-$(Get-Date -Format 'yyyyMMdd-HHmmss').log"
.\.venv\Scripts\python.exe -u src\dense_sem_index.py --index-type hnsw --threads 12 2>&1 | Tee-Object -FilePath $hnswLog
```

The index-building CLI defaults to HNSW when `--index-type` is omitted. Candidate generation below defaults to the existing FlatIP index. Use `--shard-dir` for a nondefault embedding folder, `--output` for a new index filename, and `--help` to inspect HNSW tuning options.

The full index is saved only after all shards are added. Its temporary file is renamed to the final filename on success.

## BM25 retrieval

`src/bm25_index_msmarco.py` exports `bm25_searcher`, using the `msmarco-v1-passage` prebuilt Lucene index and BM25 parameters **k1=0.9, b=0.4**.

```python
from src.bm25_index_msmarco import bm25_searcher

hits = bm25_searcher.search("example query", k=10)
```

Importing that module initializes the prebuilt index. First use may download and extract a large index into the Pyserini cache; later calls can reuse it. Java 21 must be available to the Python process.

Candidate export can instead use an existing local Lucene index with `--bm25-index "D:\path\to\lucene-index"`. That index must cover the same passages as the dense index; export checks their passage counts before processing queries.

## Stage 3: export lexical/semantic candidate pools

`src/search_sem_lex.py` reads `msmarco-dataset/queries/queries.dev.tsv` by default. For each query it:

1. Retrieves the top 1,000 BM25 passages with `k1=0.9` and `b=0.4`.
2. Encodes the query once with the same MiniLM model and normalized FP32 vectors, then retrieves the top 1,000 dense passages.
3. Deduplicates the union by original passage ID, yielding up to 2,000 candidates.
4. Initially retains the raw lexical and semantic scores returned by retrieval.
5. Computes missing lexical scores against the same Lucene index and configured BM25 similarity.
6. Computes missing semantic scores as the normalized query vector dotted with the stored FP32 passage vector.
7. Applies per-query theoretical min-max (TMM) normalization separately to the two completed score sets.
8. Streams all candidate objects, with both normalized scores, into one JSON array in a single file under the project's root `output/` folder.

FlatIP backfills reconstruct by original passage ID. HNSW backfills map the original ID to its internal index row before reconstructing the stored vector. Backfilling does not re-encode passages or modify either index.

Raw pairwise BM25 scores may show small floating-point differences from retrieved hit scores because of Lucene/Pyserini retrieval rounding and tie handling. TMM is applied after these raw scores are completed. The two normalized scores are not combined into a final ranking.

### Theoretical min-max normalization

For each query, let `U_q` be its deduplicated lexical/semantic candidate union. Each retriever has its own raw maximum over **all passages in that union**, including candidates whose scores were backfilled:

$$
M_{\mathrm{LEX},q}=\max_{d\in U_q}f_{\mathrm{LEX}}(q,d),\qquad
M_{\mathrm{SEM},q}=\max_{d\in U_q}f_{\mathrm{SEM}}(q,d).
$$

Using the theoretical infima of `0` for BM25 and `-1` for cosine similarity, the exported scores are:

$$
\phi_{\mathrm{TMM,LEX}}(q,d)=\frac{f_{\mathrm{LEX}}(q,d)}{M_{\mathrm{LEX},q}},\qquad
\phi_{\mathrm{TMM,SEM}}(q,d)=\frac{f_{\mathrm{SEM}}(q,d)+1}{M_{\mathrm{SEM},q}+1}.
$$

The zero-denominator convention is **independent for each retriever**:

- If `M_LEX,q == 0`, every candidate's normalized lexical score is `0.0`.
- If `M_SEM,q + 1 == 0`, every candidate's normalized semantic score is `0.0`.

This avoids undefined `0/0` values. A zero denominator for one retriever does not change how the other retriever is normalized. An empty union returns no rows.

These formulas use theoretical minima, not the smallest scores observed in the union. For example, raw BM25 scores `[2, 1, 4]` become `[0.5, 0.25, 1.0]`; raw cosine scores `[-0.8, -0.5, -0.2]` become `[0.25, 0.625, 1.0]`. Constant scores above the theoretical minimum normalize to `1.0`. Scores are not clipped, and only an exactly zero denominator triggers the fallback.

The existing `lexical_score` and `semantic_score` fields now contain TMM-normalized values. No raw-score fields are added, and query/passage IDs and candidate membership are unchanged. New exports use TMM; previously generated output files are not rewritten. Select a new `--output` filename when regenerating an existing raw-score export.

Each run writes one valid JSON file containing a flat array of candidates across all processed queries. Every candidate object has exactly these four fields:

```json
[
  {"query_id":"1048578","passage_id":"2026790","lexical_score":0.5,"semantic_score":0.625},
  {"query_id":"1048579","passage_id":"7066866","lexical_score":1.0,"semantic_score":0.75}
]
```

The objects above illustrate the schema, rather than measured results. Query and passage IDs are strings; both scores are JSON numbers. `query_id` identifies each candidate's query pool, and a candidate appears once per query. Pools are not split into separate files or nested query objects.

The array is written incrementally with bounded query batches and candidate pools in memory. It is completed with a closing bracket before publication; a run with no candidates produces the valid empty array `[]`. Reading the whole file with `json.load()` loads every record into RAM, so reserve that approach for small smoke-test outputs. Use incremental JSON reading for the full output.

Default output paths:

| Dense index | Output |
|---|---|
| FlatIP, default | `output/dev-flat-k1000.json` |
| HNSW | `output/dev-hnsw-k1000.json` |

A one-query smoke run still loads the chosen full index, but limits query processing and output:

```powershell
.\.venv\Scripts\python.exe -u src\search_sem_lex.py --dense-index flat --max-queries 1 --output output\dev-flat-smoke.json
```

Full development-query run with log capture:

```powershell
$candidateLog = "logs\candidates-flat-$(Get-Date -Format 'yyyyMMdd-HHmmss').log"
.\.venv\Scripts\python.exe -u src\search_sem_lex.py --dense-index flat --threads 12 2>&1 | Tee-Object -FilePath $candidateLog
```

To use the existing HNSW index instead:

```powershell
$candidateLog = "logs\candidates-hnsw-$(Get-Date -Format 'yyyyMMdd-HHmmss').log"
.\.venv\Scripts\python.exe -u src\search_sem_lex.py --dense-index hnsw --ef-search 1000 --threads 12 2>&1 | Tee-Object -FilePath $candidateLog
```

| Option | Default / purpose |
|---|---|
| `--queries` | Development-query TSV; all rows are processed unless limited |
| `--dense-index` | `flat`; choose `flat` or `hnsw` |
| `--index-path` | Override the selected default index file |
| `--bm25-index` | Optional existing local Lucene index; otherwise use the prebuilt index |
| `--output` | Override the default JSON file destination |
| `--k` | `1000` retrieved hits from each method |
| `--query-batch-size` | `32` queries per encoding/search batch |
| `--threads` | `12` FAISS CPU threads |
| `--device` | `cuda:0` for query encoding; `cpu` is available |
| `--ef-search` | `1000` for HNSW search; effective value is at least `k` |
| `--max-queries` | Optional limit for a deliberate smoke run |

```powershell
.\.venv\Scripts\python.exe src\search_sem_lex.py --help
```

The full run uses all **101,093 development queries**, including queries absent from qrels. The upper bound is **202,186,000 candidate objects** at `k=1000`. Depending on overlap and serialized score lengths, allow roughly **20-30 GB** for the single JSON file, in addition to models, indexes, and shards. A small-query limit reduces output, but does not reduce the RAM needed to load the dense index.

FlatIP scans all stored vectors, while missing lexical-score backfills can require many individual query/document computations. Full generation can be expensive. Benchmark a small query sample before selecting thread count, query batch size, or HNSW search parameters; completed indexing times do not predict candidate-generation time.

## Existing outputs, failures, and reruns

- Embedding requires an empty output directory. Use a new `--output-dir` when rebuilding.
- Index building refuses an existing final index or its `.tmp` file. Choose a new `--output` when rebuilding.
- Candidate export protects existing final/temporary outputs. It writes to a `.tmp` file, closes the JSON array and file on successful completion, then renames it to the final `.json` filename. Choose a new output filename when rerunning a smoke test or full job.
- The scripts do not implement resume. Completed embedding shards can remain after interruption, but an incomplete manifest must not be treated as a completed corpus.
- Keep log files in `logs/`, outside the embedding output folder. Temporary candidate output from an interrupted job is incomplete and may not be valid JSON; it is not published as the final file.
- Dataset files, embedding shards, and saved indexes are read as inputs to candidate export. Candidate rows go to the chosen output; first use may also populate the model and Pyserini caches described above.

The commands in this document are examples to run deliberately. Creating or reading this document does not start downloads, embedding, indexing, or the full candidate job.

