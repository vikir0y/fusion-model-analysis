"""Embed MS MARCO on CUDA and save FP32 PyTorch shards for later indexing.

Run from the project root:
    python src/dense_index_msmarco.py --batch-size 1024

Use --output-dir to choose a folder on your persistent SSD. Each .pt file
contains aligned ``embeddings`` (float32, N x 384) and ``passage_ids`` (int64).
Load one shard later with torch.load(path, map_location="cpu", weights_only=True).
This script reads the corpus without modifying it and does not build an index.
"""

import argparse
import json
import time
from itertools import islice
from pathlib import Path
from sentence_transformers import SentenceTransformer

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DIMENSIONS = 384
DEFAULT_CORPUS = PROJECT_ROOT / "msmarco-dataset" / "collection" / "collection.tsv"
DEFAULT_OUTPUT = PROJECT_ROOT / "embeddings" / "msmarco-minilm-l6-v2-fp32"


def read_batches(corpus_path, batch_size):
    """Stream TSV records, retaining their original IDs and row order."""
    with corpus_path.open("r", encoding="utf-8") as corpus:
        line_number = 0
        while lines := list(islice(corpus, batch_size)):
            passage_ids, passages = [], []
            for line in lines:
                line_number += 1
                try:
                    passage_id, passage = line.rstrip("\r\n").split("\t", 1)
                    passage_ids.append(int(passage_id))
                except ValueError as error:
                    raise ValueError(
                        f"Invalid passage ID or missing tab at corpus line {line_number}."
                    ) from error
                passages.append(passage)
            yield passage_ids, passages


def write_manifest(output_dir, manifest):
    temporary = output_dir / "manifest.json.tmp"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output_dir / "manifest.json")


def save_shard(output_dir, manifest, embedding_batches, id_batches):
    """Serialize CPU tensors; concatenation gives the final shard exact storage."""
    name = f"shard-{len(manifest['shards']):05d}.pt"
    path = output_dir / name
    temporary = path.with_suffix(".pt.tmp")
    embeddings = torch.cat(embedding_batches, dim=0)
    passage_ids = torch.cat(id_batches, dim=0)
    torch.save({"embeddings": embeddings, "passage_ids": passage_ids}, temporary)
    temporary.replace(path)
    rows = len(passage_ids)
    manifest["shards"].append(
        {"file": name, "rows": rows, "start_row": manifest["total_passages"]}
    )
    manifest["total_passages"] += rows
    write_manifest(output_dir, manifest)
    print(f"\nSaved {name}: {rows:,} passages", flush=True)
    embedding_batches.clear()
    id_batches.clear()


def encode_batch(model, passages, batch_size):
    """Retry CUDA OOM with smaller microbatches, keeping the minimum at 512."""
    while True:
        try:
            with torch.inference_mode(), torch.autocast("cuda", enabled=False):
                vectors = model.encode(
                    passages,
                    batch_size=batch_size,
                    device="cuda:0",
                    precision="float32",
                    convert_to_numpy=False,
                    convert_to_tensor=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
            return vectors, batch_size
        except torch.cuda.OutOfMemoryError:
            if batch_size == 512:
                # TODO: While encoding a batch, if the GPU runs out of memory, will that particular batch be encoded?
                # TODO: If not then we need to keep track of which batch had this issue and retry this with smaller batch size.
                raise RuntimeError(
                    "FP32 encoding ran out of GPU memory at batch size 512. "
                    "Free GPU memory before retrying with a new output folder."
                ) from None
            batch_size = max(512, batch_size // 2)
        torch.cuda.empty_cache()
        print(f"\nCUDA memory limit reached; retrying with batch size {batch_size}.", flush=True)


def embed_corpus(corpus_path, output_dir, batch_size=1024, shard_size=65536):
    """Generate embeddings only; require CUDA and protect existing outputs."""
    corpus_path = Path(corpus_path).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    if not 512 <= batch_size <= 2048:
        raise ValueError("batch_size must be between 512 and 2048.")
    if shard_size < batch_size:
        raise ValueError("shard_size must be at least batch_size.")
    if not corpus_path.is_file():
        raise FileNotFoundError(f"Corpus not found: {corpus_path}")
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError(f"Output must be an empty folder: {output_dir}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Run with CUDA-enabled PyTorch on your RTX 4080.")


    # FP32 output alone does not enforce FP32 computation. Disable TF32/AMP too.
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = SentenceTransformer(MODEL_NAME, device="cuda:0").float().eval()
    if model.get_sentence_embedding_dimension() != DIMENSIONS:
        raise RuntimeError(f"The model must produce {DIMENSIONS}-dimensional embeddings.")

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "format_version": 1,
        "model": MODEL_NAME,
        "corpus": str(corpus_path),
        "dimensions": DIMENSIONS,
        "dtype": "float32",
        "passage_id_dtype": "int64",
        "normalized": True,
        "max_seq_length": model.max_seq_length,
        "requested_batch_size": batch_size,
        "effective_batch_size": batch_size,
        "shard_target_rows": shard_size,
        "gpu": torch.cuda.get_device_name(0),
        "total_passages": 0,
        "complete": False,
        "shards": [],
    }
    write_manifest(output_dir, manifest)
    print(f"GPU: {manifest['gpu']} | FP32 | {DIMENSIONS} dimensions | batch {batch_size}")
    print(f"Corpus: {corpus_path}\nOutput: {output_dir}", flush=True)

    embedding_batches, id_batches = [], []
    pending_rows = 0
    started = time.monotonic()
    for passage_ids, passages in read_batches(corpus_path, batch_size):
        vectors, batch_size = encode_batch(model, passages, batch_size)
        if vectors.shape != (len(passages), DIMENSIONS) or vectors.dtype != torch.float32:
            raise RuntimeError("The encoder returned an unexpected embedding shape or dtype.")
        if not torch.isfinite(vectors).all().item():
            raise RuntimeError("The encoder returned non-finite embedding values.")
        # SSD serialization uses host memory; do not retain the corpus on the GPU.
        embedding_batches.append(vectors.detach().to(device="cpu").contiguous())
        del vectors
        id_batches.append(torch.tensor(passage_ids, dtype=torch.int64))
        pending_rows += len(passages)
        manifest["effective_batch_size"] = batch_size
        if pending_rows >= shard_size:
            save_shard(output_dir, manifest, embedding_batches, id_batches)
            pending_rows = 0
        encoded = manifest["total_passages"] + pending_rows
        rate = encoded / max(time.monotonic() - started, 0.001)
        print(f"\rEncoded {encoded:,} passages | {rate:,.1f} passages/s", end="", flush=True)

    if pending_rows:
        save_shard(output_dir, manifest, embedding_batches, id_batches)
    manifest["complete"] = True
    write_manifest(output_dir, manifest)
    print(f"\nFinished: {manifest['total_passages']:,} passages in {len(manifest['shards'])} shards.")
    return output_dir / "manifest.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--batch-size", type=int, default=1024, help="CUDA batch size: 512 to 2048.")
    parser.add_argument("--shard-size", type=int, default=65536, help="Target passages per .pt shard.")
    args = parser.parse_args()
    try:
        embed_corpus(args.corpus, args.output_dir, args.batch_size, args.shard_size)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
