"""Build a CPU FAISS HNSW or FlatIP index from completed MS MARCO tensor shards.

Run from the project root:
    .venv/Scripts/python.exe src/dense_sem_index.py --threads 12
    .venv/Scripts/python.exe src/dense_sem_index.py --index-type flat --threads 12

The saved index returns original passage IDs. The embedding shards and their
manifest are only read. No model loading, embedding generation, or GPU is needed.
"""

import argparse
import json
import time
from pathlib import Path

import faiss
import faiss.contrib.torch_utils  # Enables CPU PyTorch tensors in FAISS calls.
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SHARD_DIR = PROJECT_ROOT / "embeddings" / "msmarco-minilm-l6-v2-fp32"
DEFAULT_OUTPUT = PROJECT_ROOT / "indexes" / "msmarco-hnsw32-ip.faiss"
DEFAULT_FLAT_OUTPUT = PROJECT_ROOT / "indexes" / "msmarco-flat-ip.faiss"


def load_manifest(shard_dir):
    """Check completeness, metadata, shard order, and file availability."""
    manifest = json.loads((shard_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("complete") is not True:
        raise ValueError("Embedding is incomplete. Wait for manifest complete=true.")
    if manifest.get("dimensions") != 384 or manifest.get("dtype") != "float32":
        raise ValueError("Expected 384-dimensional FP32 embeddings.")
    if manifest.get("normalized") is not True:
        raise ValueError("Inner-product cosine search requires normalized embeddings.")
    if manifest.get("passage_id_dtype") != "int64":
        raise ValueError("Expected int64 passage IDs.")
    if not isinstance(manifest.get("shards"), list) or not manifest["shards"]:
        raise ValueError("The manifest must contain at least one shard.")

    expected_start = 0
    names = set()
    for entry in manifest["shards"]:
        name = entry.get("file")
        rows = entry.get("rows")
        if not isinstance(name, str) or name in names:
            raise ValueError("Shard filenames must be present and unique.")
        if not isinstance(rows, int) or rows <= 0:
            raise ValueError(f"Invalid row count for {name}.")
        if entry.get("start_row") != expected_start:
            raise ValueError(f"Non-contiguous manifest row offsets at {name}.")
        if not (shard_dir / name).is_file():
            raise FileNotFoundError(f"Missing shard: {shard_dir / name}")
        names.add(name)
        expected_start += rows
    if expected_start != manifest.get("total_passages"):
        raise ValueError("Shard row counts do not match manifest total_passages.")
    return manifest


def build_hnsw_index(
    shard_dir=DEFAULT_SHARD_DIR,
    output_path=DEFAULT_OUTPUT,
    *,
    m=32,
    ef_construction=200,
    ef_search=128,
    threads=None,
):
    """Add each CPU tensor shard to one ID-mapped HNSW index and save it."""
    shard_dir = Path(shard_dir).expanduser().resolve()
    output_path = Path(output_path).expanduser().resolve()
    temporary_path = output_path.with_name(output_path.name + ".tmp")
    if m < 2 or ef_construction < m or ef_search < 1:
        raise ValueError("Require m >= 2, ef_construction >= m, and ef_search >= 1.")
    if threads is not None and threads < 1:
        raise ValueError("threads must be a positive integer.")
    if output_path.exists() or temporary_path.exists():
        raise FileExistsError(f"Index or temporary file already exists: {output_path}")
    manifest = load_manifest(shard_dir)

    previous_threads = faiss.omp_get_max_threads()
    if threads is not None:
        faiss.omp_set_num_threads(threads)
    try:
        hnsw = faiss.IndexHNSWFlat(manifest["dimensions"], m, faiss.METRIC_INNER_PRODUCT)
        hnsw.hnsw.efConstruction = ef_construction
        hnsw.hnsw.efSearch = ef_search
        index = faiss.IndexIDMap(hnsw)
        print(
            f"CPU HNSW: M={m}, efConstruction={ef_construction}, "
            f"efSearch={ef_search}, threads={faiss.omp_get_max_threads()}",
            flush=True,
        )
        print(f"Input: {shard_dir}\nOutput: {output_path}", flush=True)
        started = time.monotonic()

        for number, entry in enumerate(manifest["shards"], start=1):
            shard = torch.load(
                shard_dir / entry["file"], map_location="cpu", weights_only=True, mmap=True
            )
            # TODO: Check the datastructure in each shard
            vectors = shard.get("embeddings")
            passage_ids = shard.get("passage_ids")
            if not isinstance(vectors, torch.Tensor) or not isinstance(passage_ids, torch.Tensor):
                raise ValueError(f"Missing embedding/ID tensors in {entry['file']}.")
            if vectors.dtype != torch.float32 or vectors.shape != (entry["rows"], 384):
                raise ValueError(f"Unexpected embedding shape or dtype in {entry['file']}.")
            if passage_ids.dtype != torch.int64 or passage_ids.shape != (entry["rows"],):
                raise ValueError(f"Unexpected passage-ID shape or dtype in {entry['file']}.")
            if not torch.isfinite(vectors).all().item():
                raise ValueError(f"Non-finite embeddings in {entry['file']}.")
            if (passage_ids < 0).any().item():
                raise ValueError(f"Passage IDs must be nonnegative in {entry['file']}.")

            index.add_with_ids(vectors.contiguous(), passage_ids.contiguous())
            if index.ntotal != entry["start_row"] + entry["rows"]:
                raise RuntimeError(f"Indexed passage count is incorrect after {entry['file']}.")
            del shard, vectors, passage_ids
            elapsed = time.monotonic() - started
            print(
                f"Shard {number}/{len(manifest['shards'])}: {index.ntotal:,}/"
                f"{manifest['total_passages']:,} passages | elapsed {elapsed / 60:.1f} min",
                flush=True,
            )

        if index.ntotal != manifest["total_passages"]:
            raise RuntimeError("Final index count does not match the embedding manifest.")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        print("Saving index to disk...", flush=True)
        faiss.write_index(index, str(temporary_path))
        temporary_path.replace(output_path)
        print(f"Saved {index.ntotal:,} passages to {output_path}", flush=True)
        return output_path
    finally:
        if threads is not None:
            faiss.omp_set_num_threads(previous_threads)


def build_flat_ip_index(
    shard_dir=DEFAULT_SHARD_DIR,
    output_path=DEFAULT_FLAT_OUTPUT,
    *,
    threads=None,
):
    """Save an exact inner-product index with original IDs and reconstruction."""
    shard_dir = Path(shard_dir).expanduser().resolve()
    output_path = Path(output_path).expanduser().resolve()
    temporary_path = output_path.with_name(output_path.name + ".tmp")
    if threads is not None and threads < 1:
        raise ValueError("threads must be a positive integer.")
    if output_path.exists() or temporary_path.exists():
        raise FileExistsError(f"Index or temporary file already exists: {output_path}")
    manifest = load_manifest(shard_dir)

    previous_threads = faiss.omp_get_max_threads()
    if threads is not None:
        faiss.omp_set_num_threads(threads)
    try:
        index = faiss.IndexIDMap2(faiss.IndexFlatIP(manifest["dimensions"]))
        print(f"CPU FlatIP: threads={faiss.omp_get_max_threads()}", flush=True)
        print(f"Input: {shard_dir}\nOutput: {output_path}", flush=True)
        started = time.monotonic()

        for number, entry in enumerate(manifest["shards"], start=1):
            shard = torch.load(
                shard_dir / entry["file"], map_location="cpu", weights_only=True, mmap=True
            )
            vectors = shard.get("embeddings")
            passage_ids = shard.get("passage_ids")
            if not isinstance(vectors, torch.Tensor) or not isinstance(passage_ids, torch.Tensor):
                raise ValueError(f"Missing embedding/ID tensors in {entry['file']}.")
            if vectors.dtype != torch.float32 or vectors.shape != (entry["rows"], 384):
                raise ValueError(f"Unexpected embedding shape or dtype in {entry['file']}.")
            if passage_ids.dtype != torch.int64 or passage_ids.shape != (entry["rows"],):
                raise ValueError(f"Unexpected passage-ID shape or dtype in {entry['file']}.")
            if not torch.isfinite(vectors).all().item():
                raise ValueError(f"Non-finite embeddings in {entry['file']}.")
            if (passage_ids < 0).any().item():
                raise ValueError(f"Passage IDs must be nonnegative in {entry['file']}.")

            index.add_with_ids(vectors.contiguous(), passage_ids.contiguous())
            if index.ntotal != entry["start_row"] + entry["rows"]:
                raise RuntimeError(f"Indexed passage count is incorrect after {entry['file']}.")
            del shard, vectors, passage_ids
            elapsed = time.monotonic() - started
            print(
                f"Shard {number}/{len(manifest['shards'])}: {index.ntotal:,}/"
                f"{manifest['total_passages']:,} passages | elapsed {elapsed / 60:.1f} min",
                flush=True,
            )

        if index.ntotal != manifest["total_passages"]:
            raise RuntimeError("Final index count does not match the embedding manifest.")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        print("Saving index to disk...", flush=True)
        faiss.write_index(index, str(temporary_path))
        temporary_path.replace(output_path)
        print(f"Saved {index.ntotal:,} passages to {output_path}", flush=True)
        return output_path
    finally:
        if threads is not None:
            faiss.omp_set_num_threads(previous_threads)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-dir", type=Path, default=DEFAULT_SHARD_DIR)
    parser.add_argument("--index-type", choices=("hnsw", "flat"), default="hnsw")
    parser.add_argument("--output", type=Path, help="Index filename; default depends on --index-type.")
    parser.add_argument("--m", type=int, default=32, help="HNSW graph connectivity.")
    parser.add_argument("--ef-construction", type=int, default=200)
    parser.add_argument("--ef-search", type=int, default=128)
    parser.add_argument("--threads", type=int, help="CPU threads; default: FAISS/OpenMP setting.")
    args = parser.parse_args()
    try:
        if args.index_type == "flat":
            build_flat_ip_index(
                args.shard_dir,
                args.output or DEFAULT_FLAT_OUTPUT,
                threads=args.threads,
            )
        else:
            build_hnsw_index(
                args.shard_dir,
                args.output or DEFAULT_OUTPUT,
                m=args.m,
                ef_construction=args.ef_construction,
                ef_search=args.ef_search,
                threads=args.threads,
            )
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
