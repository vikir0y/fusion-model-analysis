from pyserini.search.lucene import LuceneSearcher

bm25 = LuceneSearcher.from_prebuilt_index('msmarco-v1-passage')