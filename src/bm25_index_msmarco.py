"""Shared BM25 searcher.

Import with: from src.bm25_index_msmarco import bm25_searcher
"""

from pyserini.search.lucene import LuceneSearcher

__all__ = ["bm25_searcher"]

bm25_searcher = LuceneSearcher.from_prebuilt_index('msmarco-v1-passage')
bm25_searcher.set_bm25(k1=0.9, b=0.4)
