import unittest
from rag_eval import BM25, chunk_words, chunk_sentences, recall_at_k, reciprocal_rank, ndcg_at_k, evaluate

DOCS = [
    "The refund policy allows returns within thirty days of purchase.",
    "Our office is closed on public holidays and weekends.",
    "Shipping takes five to seven working days for domestic orders.",
    "Password reset links expire after one hour.",
]


class RagTests(unittest.TestCase):
    def test_bm25_finds_the_right_doc(self):
        idx = BM25(DOCS)
        self.assertEqual(idx.search("how long do password reset links last", 1), [3])
        self.assertEqual(idx.search("refund returns", 1), [0])

    def test_chunk_words_overlap(self):
        text = " ".join(str(i) for i in range(100))
        chunks = chunk_words(text, size=30, overlap=10)
        self.assertTrue(chunks[0].split()[-10:] == chunks[1].split()[:10])
        with self.assertRaises(ValueError):
            chunk_words(text, size=10, overlap=10)

    def test_chunk_sentences_keeps_sentences_whole(self):
        chunks = chunk_sentences("One. Two! Three? Four. Five.", per_chunk=2)
        self.assertEqual(chunks, ["One. Two!", "Three? Four.", "Five."])

    def test_metrics(self):
        self.assertEqual(recall_at_k([5, 1, 2], {1, 9}, 2), 0.5)
        self.assertEqual(reciprocal_rank([5, 1, 2], {1}), 0.5)
        self.assertEqual(reciprocal_rank([5, 6], {1}), 0.0)
        self.assertAlmostEqual(ndcg_at_k([1, 2], {1, 2}, 2), 1.0)
        self.assertLess(ndcg_at_k([9, 1], {1}, 2), 1.0)

    def test_evaluate(self):
        idx = BM25(DOCS)
        cases = [("refund returns", {0}), ("shipping days domestic", {2}), ("password reset", {3})]
        m = evaluate(idx, cases, k=2)
        self.assertEqual(m["recall@k"], 1.0)
        self.assertEqual(m["mrr"], 1.0)


if __name__ == "__main__":
    unittest.main()
