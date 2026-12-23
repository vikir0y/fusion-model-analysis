# analysis-fusion-models

MS MARCO passage retrieval with BM25 and dense embeddings. The current pipeline generates normalized, 384-dimensional FP32 embeddings on an NVIDIA RTX 4080, saves them as reusable PyTorch shards, builds CPU FAISS indexes, exports lexical/semantic candidate pools, samples 500 pairs per query, grades sampled pairs through the OpenAI API, and plots a balanced dataset of 20,000 positive and 20,000 negative pairs.

```text
collection.tsv -> GPU embeddings -> .pt shards + manifest -> CPU FlatIP or HNSW index
queries.dev.tsv -> BM25 top-k + dense top-k -> deduplicated candidates with both scores
candidate JSON -> sample 500 pairs/query -> sampled JSON
sampled JSON + query/passage text -> OpenAI relevance grades -> SQLite checkpoint + final JSON
qrels + full candidate scores + graded negatives -> 40,000-pair plot dataset -> scatter PNG/window
```

The corpus, queries, qrels, completed embeddings, and existing indexes are inputs to later stages. The scripts read the relevant inputs without modifying them. Sampling does not assign relevance labels; the later grading stage assigns model-generated grades from 0 through 3.

To view the existing scatter plot, go directly to [Stage 6](#stage-6-build-and-view-the-scatter-plot). Reopening it does not require rerunning embeddings, retrieval, sampling, or paid relevance grading.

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
| FlatIP candidate pool: 181,833,257 pairs | `output/dev-flat-k1000.json` | 22,269,218,572 bytes |
| Sample: 50,546,500 pairs, 500 for each of 101,093 queries | `output/dev-flat-k1000-sampled-500-per-query.json` | 6,193,050,339 bytes |
| Graded sample: 22,390 pairs, including 20,000 grades 0/1 | `output/msmarco-relevance-graded.json` | 3,223,653 bytes |
| Balanced plot dataset: 40,000 distinct pairs | `output/msmarco-20-20-plot-pairs.json` | 5,711,128 bytes |
| Scatter plot | `output/msmarco-20-20-plot-pairs.png` | 1,106,971 bytes |

These figures describe the current local artifacts, rather than a runtime estimate for future runs. Skip completed stages unless rebuilding into a new output location.

## Repository layout

```text
requirements.txt
src/
  bm25_index_msmarco.py       Importable BM25 searcher
  msmarco_embedding.py        GPU embedding and persistent shard generation
  dense_sem_index.py          CPU HNSW/FlatIP index construction
  search_sem_lex.py           Development-query candidate-pool export
  samp_queries_mrmarco.py     Uniform random sampling of pairs within each query
  samp_20k_pairs_msmarco.py    OpenAI relevance grading with checkpoint/resume
  lex_sem_plot.py             Balanced positive/negative dataset and scatter plot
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
  dev-flat-k1000-sampled-500-per-query.json
  msmarco-relevance-graded.json                     Published when grading finishes
  msmarco-relevance-graded.json.checkpoint.sqlite3  Saved progress during grading
  msmarco-20-20-plot-pairs.json                    Reusable 20k-positive/20k-negative dataset
  msmarco-20-20-plot-pairs.png                     Saved scatter plot
logs/
```

The current embedding entry point is `src/msmarco_embedding.py`. Earlier versions of the project used the filename `dense_index_msmarco.py`. The current sampling entry point is `src/samp_queries_mrmarco.py`; earlier conversation examples used `sampling_queries_mrmarco.py`.

Git currently ignores `.venv/`, `embeddings/`, `indexes/`, `output/`, `msmarco-dataset/`, `quora-dataset/`, and `logs/`. New logs and generated data are ignored by default. Earlier log files already tracked by Git remain tracked despite the ignore rule. Source code, requirements, and documentation are maintained in the repository.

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
| OpenAI Python SDK, for relevance grading | `3.66.0`, installed separately from `requirements.txt` |
| Matplotlib, for the scatter plot | `3.11.2`, installed separately from `requirements.txt` |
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

For Stage 5, install the OpenAI SDK in the same environment if it is not already installed:

```powershell
.\.venv\Scripts\python.exe -m pip install "openai==3.66.0"
```

`requirements.txt` currently covers the retrieval stack and does not list `openai`. The installed SDK supplies its own transport dependencies; this grading script does not require a tokenizer package. Sampling uses only Python's standard library. Relevance grading uses the local CPU for text lookup and bookkeeping, with model inference performed remotely by OpenAI.

For Stage 6, install Matplotlib in the same environment if it is not already installed:

```powershell
.\.venv\Scripts\python.exe -m pip install "matplotlib==3.11.2"
```

`requirements.txt` also does not currently list `matplotlib`. The plotting stage runs locally using Matplotlib and existing JSON/TSV inputs. It does not require an API key, API credits, Java, FAISS, or a GPU.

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

Query encoding uses the selected PyTorch device, normally the GPU. BM25, the installed CPU FAISS search, candidate unions, missing-score completion, and TMM normalization run on the CPU. Query encoding and retrieval are batched, while the outer query-batch loop finishes one batch before starting the next.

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

## Stage 4: sample 500 pairs per query

`src/samp_queries_mrmarco.py` reads `output/dev-flat-k1000.json` and selects **500 distinct pairs per query**, uniformly at random without replacement. The default seed is **42**. Repeating the same input, seed, and implementation reproduces the selected subset; selected rows are written in their original order.

This is an intermediate candidate sample. All input pairs are eligible, including pairs that may also appear in qrels. The sampler does not read qrels, exclude known positives, assign labels, or create a set of 20,000 negatives.

The completed local sample contains **50,546,500 pairs across 101,093 queries**, exactly 500 per query. Its default path is:

```text
output/dev-flat-k1000-sampled-500-per-query.json
```

The output is a single JSON array with the same four fields as Stage 3: `query_id`, `passage_id`, `lexical_score`, and `semantic_score`. Original IDs and TMM-normalized scores are preserved; sampling does not recompute or renormalize them.

To create a new sample with terminal logging, run these commands separately from the project root. Skip this stage if the completed sample above is already available:

```powershell
$samplingLog = "logs\sampling-$(Get-Date -Format 'yyyyMMdd-HHmmss').log"
.\.venv\Scripts\python.exe -u src\samp_queries_mrmarco.py --samples-per-query 500 --seed 42 2>&1 | Tee-Object -FilePath $samplingLog
```

| Option | Default / purpose |
|---|---|
| `--input` | `output/dev-flat-k1000.json` |
| `--output` | `output/<input-stem>-sampled-<N>-per-query.json` |
| `--samples-per-query` | `500` |
| `--seed` | `42` |
| `--log-every` | Progress every `1000` completed queries |

The reader expects the project's JSON-array layout: one candidate object per line, with all candidates for each query contiguous. It holds one query's candidates in memory plus the set of query IDs already encountered. It rejects malformed records, non-finite scores, duplicate passages within a query, repeated noncontiguous query groups, and queries with fewer candidates than requested. It fails instead of duplicating candidates to reach 500.

The sampler refuses an existing final output or `.tmp` output, and publishes the completed JSON only after processing the input successfully. It does not implement resume. To produce a different sample, choose a new `--output` filename.

```powershell
.\.venv\Scripts\python.exe src\samp_queries_mrmarco.py --help
```

## Stage 5: grade sampled pairs with OpenAI

`src/samp_20k_pairs_msmarco.py` streams the sampled JSON, looks up query text in `msmarco-dataset/queries/queries.dev.tsv`, and looks up passage text in `msmarco-dataset/collection/collection.tsv`. The configured default model is **`gpt-6-luna`** through Chat Completions, with `reasoning_effort="none"`. Model availability and current pricing are listed on the [OpenAI model page](https://developers.openai.com/api/docs/models/gpt-6-luna).

The original GPT-3.5 Turbo request was replaced because that model is no longer available in the API. See its [model status](https://developers.openai.com/api/docs/models/gpt-3.5-turbo).

### Relevance grades and run scope

The authoritative grading prompt is the `PROMPT` constant in the source file. It contains the rubric and labeled examples, and requests a one- or two-sentence explanation followed by exactly one grade digit on the last line.

| Grade | Meaning | Counts toward the negative target? |
|---|---|---|
| `0` | Unrelated to the query | Yes |
| `1` | Related to the topic but does not answer | Yes |
| `2` | Partial, unclear, or buried answer | No |
| `3` | Direct and precise answer | No |

These are model-generated relevance judgments, rather than additional human qrels. The four-level scale differs from the binary qrels label, where `1` means relevant. Review prompt examples against the rubric before a large grading run. The grading script does not use qrels to exclude or override any pairs.

Choose exactly one scope flag:

- `--target-negatives 20000`: process input order until exactly 20,000 accepted grades of `0` or `1` have been collected, provided enough negatives are available. The last local batches are capped by the remaining negative target.
- `--all-pairs`: grade every pair in the input, currently 50,546,500 pairs in the complete sample.

**Both modes save every judged pair**, including grades `2` and `3`. Therefore collecting 20,000 negatives can require more than 20,000 API calls and produce more than 20,000 output entries. Despite the script's filename, it does not randomly select 20,000 rows. Stopping early follows the existing query order and may cover only the earlier query pools.

`--max-pairs N` optionally caps the input rows processed, for example during a pilot. If that cap or the end of input is reached before the negative target, the script still exports the judged pairs and logs a warning that the target was not reached.

### API key and billing setup

Create a key for the intended project on the [API keys page](https://platform.openai.com/api-keys). The organization needs usable API credits or an appropriate billing arrangement. Manage this on the [API billing page](https://platform.openai.com/account/billing); API billing is separate from ChatGPT billing. See the [prepaid billing guide](https://help.openai.com/en/articles/8264644-setting-up-and-managing-prepaid-api-billing).

In the **same VS Code PowerShell terminal** used to launch grading, set the key if it is not already set. This command prompts for it without displaying the entered value:

```powershell
$env:OPENAI_API_KEY = [System.Net.NetworkCredential]::new("", (Read-Host "OpenAI API key" -AsSecureString)).Password
```

Check that it is present without printing the key:

```powershell
[bool]$env:OPENAI_API_KEY
```

The result should be `True`. The variable lasts for that terminal session, and the SDK reads it automatically. Keep the actual key out of source files, documentation, Git, and logs.

### Local validation and a small API pilot

A dry run resolves the first five pairs without making API requests or creating a checkpoint/output:

```powershell
.\.venv\Scripts\python.exe -u src\samp_20k_pairs_msmarco.py --all-pairs --max-pairs 5 --dry-run
```

The dry run still scans the full corpus once to build byte offsets, then checks the requested local sample. It validates local lookup and prompt formatting, not API credentials, billing, model access, or live model response behavior. The corpus lookup validates sequential passage IDs from `0` and uses a read-only memory map; the offset array for the current corpus takes approximately 67.5 MiB.

A paid pilot can use a separate output so it does not occupy the full run's output path:

```powershell
$pilotLog = "logs\relevance-pilot-$(Get-Date -Format 'yyyyMMdd-HHmmss').log"
.\.venv\Scripts\python.exe -u src\samp_20k_pairs_msmarco.py --all-pairs --max-pairs 100 --output output\msmarco-relevance-pilot.json --rpm 5000 --tpm 2000000 2>&1 | Tee-Object -FilePath $pilotLog
```

The pilot and the grading commands below make paid API requests. Use pilot results to inspect grading quality, token usage, the negative fraction, and achieved throughput.

### Run grading with terminal logs

Use the existing `logs/` folder. If it is absent in a new checkout, create it once with `New-Item -ItemType Directory -Force -Path logs | Out-Null`. Run the following separately and in order, after setting the API key. These commands start a fresh grading job; use the resume command below instead when its checkpoint already exists.

```powershell
$logPath = "logs\relevance-$(Get-Date -Format 'yyyyMMdd-HHmmss').log"
.\.venv\Scripts\python.exe -u src\samp_20k_pairs_msmarco.py --model gpt-6-luna --target-negatives 20000 --workers 64 --batch-size 256 --rpm 5000 --tpm 2000000 2>&1 | Tee-Object -FilePath $logPath
```

To grade the entire input instead, replace `--target-negatives 20000` with `--all-pairs`. The two scope flags cannot be combined.

`-u` keeps Python output unbuffered. `2>&1` merges error/progress messages into the captured stream, and `Tee-Object` displays it in the terminal while writing the timestamped log. These logs contain terminal messages; full model replies and pair-level grades are stored in the checkpoint, and the final graded rows go to JSON.

### Batch size, concurrency, and rate limits

**The current implementation sends one query-passage pair per OpenAI request.** A local batch of 256 pairs normally queues 256 separate requests, with up to 64 workers, subject to rate limits. As requests finish, workers pick up queued pairs. The next local batch starts after the current batch finishes. Increasing `--batch-size` does not put multiple pairs into one API request.

| Option | Code default / purpose |
|---|---|
| `--input` | `output/dev-flat-k1000-sampled-500-per-query.json` |
| `--queries` | `msmarco-dataset/queries/queries.dev.tsv` |
| `--corpus` | `msmarco-dataset/collection/collection.tsv` |
| `--model` | `gpt-6-luna` |
| `--workers` | `64`, maximum concurrent worker calls |
| `--batch-size` | `256`, maximum pairs buffered/scheduled in a local batch |
| `--rpm` | `300`, request budget per minute |
| `--tpm` | `300000`, conservative token-reservation budget per minute |
| `--max-output-tokens` | `256`, maximum completion tokens per request |
| `--max-retries` | `5`, up to six total attempts per pair for transient errors |
| `--timeout` | `60` seconds per API attempt, not a deadline for the whole retry sequence |
| `--max-pairs` | Optional absolute input-row cap, not an additional count on resume |
| `--output` | `output/msmarco-relevance-graded.json` |
| `--checkpoint` | `<output-path>.checkpoint.sqlite3` |
| `--resume` | Reuse an existing matching checkpoint |
| `--dry-run` | Resolve the first local batch without API calls or output writes |

The workspace owner's reported limits are **5,000 RPM and 2,000,000 TPM**. The commands above override the lower code defaults with those values. Use limits allowed for the project actually associated with the API key; account limits do not automatically update local CLI defaults. See [OpenAI rate limits](https://developers.openai.com/api/docs/guides/rate-limits).

The limiter uses a deliberately conservative reservation, rather than a verified model-token count:

```text
estimated_tokens = UTF-8 bytes of the complete formatted prompt + max_output_tokens + 128
```

It shares request and token budgets across workers and tracks token reservations in a rolling 60-second window. The RPM pacing interval is `60 / rpm` seconds. The approximate sustained ceiling in requests per second is:

```text
min(rpm / 60, tpm / (60 * average_reserved_tokens), workers / average_API_latency_seconds)
```

For an illustrative average reservation of about 4,811 units per pair, the code defaults allow approximately 62 pairs/minute; `--rpm 5000 --tpm 2000000` raises the token-budget ceiling to approximately 416 pairs/minute. These are calculations, not measured model performance. Actual request lengths, latency, retries, batch boundaries, and checkpoint writes affect throughput. Short bursts and waits are possible, and more workers alone cannot overcome the token budget.

The reservation is not the billed input/output token count. The SDK response exposes `usage.prompt_tokens`, `usage.completion_tokens`, and `usage.total_tokens`; the current checkpoint records only their combined `total_tokens` value. Use current model pricing and observed usage for cost estimates.

### Graded output and checkpoints

At normal completion or the selected stopping point, the script exports one flat JSON array to:

```text
output/msmarco-relevance-graded.json
```

Each entry contains exactly five fields. The following is an illustrative format example, not a measured model judgment:

```json
[
  {"query_id":"1048578","passage_id":"12854","lexical_score":0.42,"semantic_score":0.78,"relevance_score":1}
]
```

Original IDs and scores are preserved, and `relevance_score` is an integer from `0` through `3`. Explanations and API metadata are not added to this final five-field schema.

Progress is saved separately to a SQLite database:

```text
output/msmarco-relevance-graded.json.checkpoint.sqlite3
```

The checkpoint stores original candidate rows, accepted grades, raw replies, combined token usage, request IDs, errors, run identity, and the input position. SQLite can also create `-wal` and `-shm` sidecar files during use.

Each completed response is committed to the checkpoint as it is received. After a complete local batch succeeds, the next input position is committed. The next batch then starts. There is one checkpoint for the run, rather than a new file for each batch. The final JSON is exported at the end, not after every batch, and is published by renaming a completed `.tmp` file.

The prompt requests a final nonempty line containing one digit `0` through `3`. For a completed, non-refused response, the parser also accepts that digit after sentence-ending punctuation and whitespace at the end of the explanation, such as `The passage does not answer the query. 0`. It does not extract arbitrary trailing numbers or accept decimal/out-of-range grades. API errors, incomplete responses, and malformed grades are recorded as errors, never converted into grade `0`. Temporary errors are retried with rate limiting and backoff; permanent failures stop the run while retaining completed judgments.

### Resume an interrupted run

A first run omits `--resume` and creates its checkpoint automatically. After the previous process has exited, an interrupted run can use the same paths and generation settings with `--resume`:

```powershell
$resumeLog = "logs\relevance-resume-$(Get-Date -Format 'yyyyMMdd-HHmmss').log"
.\.venv\Scripts\python.exe -u src\samp_20k_pairs_msmarco.py --model gpt-6-luna --target-negatives 20000 --workers 64 --batch-size 256 --rpm 5000 --tpm 2000000 --resume 2>&1 | Tee-Object -FilePath $resumeLog
```

Resume requires an existing, recognized checkpoint. Already accepted grades are reused; missing or failed ungraded rows can be requested again. Saved results minimize repeated work, but a request completed remotely before its response was saved locally can still be repeated after an interruption.

Before submitting requests, resume also rechecks saved completed responses whose only error was the earlier strict final-line grade format. If the parser can now read the grade unambiguously, it saves that judgment locally and skips another API request for that pair. This recovery preserves the original reply, token usage, request ID, and scores; it does not reinterpret refusals, truncated replies, or API errors as grades.

Checkpoint identity includes the resolved paths, sizes, and modification times of all three input files; the model; the prompt hash; the output-token limit; and the reasoning setting. A changed prompt, model, input identity, or output-token limit requires a separate grading checkpoint. Workers, local batch size, RPM, and TPM can change during resume without invalidating saved grades. Editing this documentation does not change checkpoint identity.

Existing final JSON or `.tmp` outputs remain protected even with `--resume`. If a pilot finished successfully and published its JSON, continue its paid labels into a **new output** by explicitly selecting the old checkpoint, removing the pilot's input cap, and using `--resume`:

```powershell
$continuationLog = "logs\relevance-after-pilot-$(Get-Date -Format 'yyyyMMdd-HHmmss').log"
.\.venv\Scripts\python.exe -u src\samp_20k_pairs_msmarco.py --target-negatives 20000 --output output\msmarco-relevance-after-pilot.json --checkpoint output\msmarco-relevance-pilot.json.checkpoint.sqlite3 --resume --rpm 5000 --tpm 2000000 2>&1 | Tee-Object -FilePath $continuationLog
```

Use a larger or removed `--max-pairs` limit when continuing a pilot. Run only one process against a given checkpoint at a time. To start an independent grading experiment, choose a new output and checkpoint instead of reusing saved labels from a different prompt.

```powershell
.\.venv\Scripts\python.exe src\samp_20k_pairs_msmarco.py --help
```

## Stage 6: build and view the scatter plot

`src/lex_sem_plot.py` creates or reuses a balanced dataset of **40,000 unique query-passage pairs** and plots their stored lexical and semantic scores. The 20,000-per-class counts apply across the whole dataset. It uses the final graded JSON from Stage 5, rather than reading or altering the SQLite grading checkpoint.

| Input | Purpose |
|---|---|
| `msmarco-dataset/qrels.dev.tsv` | Human-judged positive pairs: query ID in column 1, passage ID in column 3, relevance `1` in column 4 |
| `output/dev-flat-k1000.json` | Stored lexical/semantic scores for qrels-positive pairs |
| `output/msmarco-relevance-graded.json` | Eligible model-graded negatives with relevance `0` or `1` |

### Building the balanced dataset

When no valid saved dataset is available, the script:

1. Reads the qrels positives and deduplicates query-passage keys.
2. Reads the graded JSON and excludes **all known qrels-positive pairs** from the grade-0/1 negative population. It reports how many were found and excluded, and checks that 20,000 eligible negatives remain before scanning the large candidate file.
3. Streams the full candidate JSON once, retaining the stored scores for matching qrels pairs. Qrels positives absent from the candidate pool are counted and skipped; their scores are not synthesized.
4. Uniformly samples 20,000 from the complete matched-positive population, without replacement, using seed **42**, and assigns `relevance_score: 3` to those selected positives.
5. Uniformly selects 20,000 eligible negatives without replacement, retaining their original relevance grades `0` or `1`.
6. Saves the 20,000 positive rows followed by the 20,000 negative rows into one JSON array:

```text
output/msmarco-20-20-plot-pairs.json
```

The format is the same five-field schema shown in Stage 5: `query_id`, `passage_id`, `lexical_score`, `semantic_score`, and `relevance_score`. Query/passage IDs and both scores are preserved. Assigning grade `3` to qrels positives is a **plotting convention requested for this dataset**, not a claim that the API assigned those pairs grade `3`. No scores are recomputed, clipped, or normalized again.

If there are fewer than 20,000 eligible negatives or fewer than 20,000 matched positives, the script reports an error instead of duplicating pairs or inventing scores. Only qrels-matching rows are retained during the large-file scan; the complete candidate JSON is never loaded into RAM.

The latest read-only check of the local inputs found **0 known qrels-positive pairs among the 20,000 graded negatives**, so **0 were excluded**. The existing plot dataset was verified to contain 40,000 distinct pairs: 20,000 grade `3`, 12,327 grade `0`, and 7,673 grade `1`. Negative rows match their original graded records. Exclusion counts are recalculated on a new build or explicit rebuild, not on cached viewing runs.

### Run the plot and view it next time

Run this from the project root in the VS Code PowerShell terminal:

```powershell
.\.venv\Scripts\python.exe -u src\lex_sem_plot.py --show
```

On the first build, this command scans the large candidate pool and creates the balanced JSON. On later runs, a valid saved 40,000-pair JSON is reused, so the positive/negative sampling and candidate scan are skipped. `--show` opens an interactive plot window after saving the PNG.

The default image is:

```text
output/msmarco-20-20-plot-pairs.png
```

You can open that PNG directly in VS Code without rerunning the script. To save/regenerate the image without opening a window, omit `--show`:

```powershell
.\.venv\Scripts\python.exe -u src\lex_sem_plot.py
```

These viewing commands reuse the JSON but regenerate the figure, replacing an existing PNG at the chosen figure path. They do not make OpenAI requests or modify source data or grading checkpoints.

To capture terminal messages for a deliberate build or viewing run:

```powershell
$plotLog = "logs\lex-sem-plot-$(Get-Date -Format 'yyyyMMdd-HHmmss').log"
.\.venv\Scripts\python.exe -u src\lex_sem_plot.py --show 2>&1 | Tee-Object -FilePath $plotLog
```

### Plot appearance

| Property | Setting |
|---|---|
| X-axis | Semantic score |
| X ticks | `0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0` |
| Y-axis | Lexical score |
| Y ticks | `0.0, 0.2, 0.4, 0.6, 0.8, 1.0` |
| Axis limits | `0.0` through `1.0` on both axes, using linear scales |
| Positives | Red dots: 20,000 selected qrels pairs, stored as grade `3` |
| Negatives | Black dots: 20,000 model-graded `0`/`1` pairs |
| Saved image | PNG, 200 DPI by default |

The axes use the TMM-normalized scores from Stage 3; the semantic axis is not raw cosine similarity. Markers are semi-transparent to reveal overlap. The drawing order is shuffled with the seed so that one whole class is not always drawn over the other. This does not reorder or rewrite the saved JSON.

The scatter compares the requested two cohorts. Qrels positives can span more queries than the negative pool collected by input-order early stopping, so the plot should not be interpreted as a comparison with matched query coverage.

### Cache validation and deliberate rebuilding

A cached file is reused only if it contains exactly 40,000 unique pairs, exactly 20,000 grade-3 positives and 20,000 grade-0/1 negatives, the five required fields, valid string IDs, and finite scores within `[0, 1]`. Grade `2`, duplicate pairs, and incorrect class counts are rejected. The small plot cache may use ordinary compact or pretty-printed JSON formatting.

The cache is validated before raw-source existence checks, so an already built dataset can be plotted even when the large candidate input is unavailable. Cache reuse trusts the saved cohort: it does not recheck the current qrels, source modifications, or exclusion counts. Changing `--seed` during a viewing run changes drawing order but does not resample the saved pairs.

Use `--rebuild` only when deliberately selecting a new dataset, for example after changing input files or the sampling seed:

```powershell
.\.venv\Scripts\python.exe -u src\lex_sem_plot.py --rebuild --show
```

An invalid existing cache produces an error explaining that `--rebuild` is required; it is not silently overwritten. Rebuilding requires all three inputs, rescans the full candidate file, and replaces the existing dataset only after successful selection and validation. A failed rebuild leaves the existing dataset intact. A stale `.tmp` file prevents publication until it is resolved or another output path is selected. There is no resume mechanism for the plot-dataset build.

| Option | Default / purpose |
|---|---|
| `--qrels` | `msmarco-dataset/qrels.dev.tsv` |
| `--candidates` | `output/dev-flat-k1000.json` |
| `--graded` | `output/msmarco-relevance-graded.json` |
| `--output` | `output/msmarco-20-20-plot-pairs.json` |
| `--figure` | The selected dataset output path with a `.png` extension |
| `--pairs-per-class` | `20000`; total dataset size is twice this value |
| `--seed` | `42`, for sampling on build/rebuild and drawing order on every plot |
| `--log-every` | Full-pool scan progress every `5000000` records |
| `--rebuild` | Explicitly regenerate and replace the dataset after successful validation |
| `--show` | Also open an interactive plot window; the PNG is saved either way |

```powershell
.\.venv\Scripts\python.exe src\lex_sem_plot.py --help
```

## Existing outputs, failures, and reruns

- Embedding requires an empty output directory. Use a new `--output-dir` when rebuilding.
- Index building refuses an existing final index or its `.tmp` file. Choose a new `--output` when rebuilding.
- Candidate export protects existing final/temporary outputs. It writes to a `.tmp` file, closes the JSON array and file on successful completion, then renames it to the final `.json` filename. Choose a new output filename when rerunning a smoke test or full job.
- Embedding, index building, candidate export, and random sampling do not implement resume. Completed embedding shards can remain after interruption, but an incomplete manifest must not be treated as a completed corpus. OpenAI grading supports the checkpoint/resume workflow described in Stage 5.
- Plotting reuses a valid balanced JSON dataset. Rebuilding that dataset rescans its sources and does not resume a partial build; ordinary viewing regenerates only the figure.
- Keep log files in `logs/`, outside the embedding output folder. Temporary candidate output from an interrupted job is incomplete and may not be valid JSON; it is not published as the final file.
- Dataset files, embedding shards, and saved indexes are read as inputs to candidate export. Candidate rows go to the chosen output; first use may also populate the model and Pyserini caches described above.
- Sampling, grading, and plot-dataset construction read their source JSON/TSV inputs without modifying them. Keep the project's one-object-per-line JSON-array layout for streamed candidate, sampled, and graded inputs. The bounded plot cache additionally supports compact or pretty-printed JSON. Logs, checkpoints, graded data, the plot dataset, and the PNG are separate artifacts.

The commands in this document are examples to run deliberately. Creating or reading this document does not start downloads, embedding, indexing, candidate generation, sampling, paid API requests, or plot building/rendering. When scripts change, recheck this guide's filenames, CLI defaults, output schemas, and rerun behavior against the corresponding source and `--help` output.

