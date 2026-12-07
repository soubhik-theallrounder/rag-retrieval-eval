# rag-retrieval-eval

Before blaming the language model for a bad answer, check whether the right passage was even retrieved. This is a small Python toolkit for doing that check. It has no dependencies.

## What is in it

- `BM25`: a keyword search index you can build over your chunks.
- `chunk_words` and `chunk_sentences`: two ways to cut documents, so you can compare them.
- `recall_at_k`, `reciprocal_rank`, `ndcg_at_k` and `evaluate`: score a retriever against a small set of questions where you know which chunk holds the answer.

```python
from rag_eval import BM25, chunk_sentences, evaluate

chunks = chunk_sentences(document_text, per_chunk=3)
index = BM25(chunks)
evaluate(index, [("how long do refunds take", {4})], k=3)
```

`python demo.py` compares chunk sizes on a short policy text. Chunking choices move the scores more than most people expect.

## Tests
```
python -m unittest discover
```

## Limits
BM25 matches words, not meaning, so it will miss paraphrases. The point of keeping it simple is that you can swap in your own retriever (it only needs a `search(query, k)` method) and compare it against this baseline.

MIT licensed.
