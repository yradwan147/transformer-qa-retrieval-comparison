# Transformer QA — Retrieval Comparison

Final project for Udacity's *NLP / Generative AI* nanodegree (nd101). A
side-by-side comparison of three retrieval approaches on the same query
set: classical BM25, static Word2Vec embeddings, and a modern sentence
transformer. Includes a Streamlit demo, a unified comparison notebook,
and a 20-test pytest suite.

## Repo layout

```
project/starter/
├── src/
│   ├── bm25_retriever.py             tokenise → BM25Okapi → top-k by score
│   ├── word2vec_retriever.py         pre-process → Word2Vec → mean-pool → cosine
│   ├── transformer_retriever.py      sentence-transformers + cosine
│   ├── evaluator.py                  Recall@k, Precision@k, MRR
│   ├── data_loader.py
│   └── utils.py
├── streamlit/
│   ├── app.py                        Streamlit demo UI
│   ├── rag_system.py
│   └── demo_data.py
├── notebooks/
│   └── unified_retrieval_comparison.ipynb   end-to-end side-by-side
├── tests/                            20 passing pytest tests
└── requirements.txt
```

## What I implemented (search for `YOUR CODE HERE` markers)

### `BM25Retriever`
* `build_index` — `tokenized_corpus = [doc.lower().split() for doc in corpus_texts]`,
  then `BM25Okapi(..., k1=self.k1, b=self.b)`.
* `retrieve` — same lower-case-split tokenisation for queries,
  `bm25.get_scores`, `np.argsort(...)[::-1][:k]`.

### `TransformerRetriever`
* `build_index` — `model.encode(corpus_texts, normalize_embeddings=True, ...)`.
* `retrieve` — encode queries the same way; cosine sim is just
  `query_embeddings @ corpus_embeddings.T`; partition + arg-sort to
  top-k.

### `Word2VecRetriever`
* `_text_to_vector` — mean-pool every word vector that exists in
  `self.model.wv`; zero vector if none match.
* `build_index` — pre-process every doc, train `Word2Vec(...)`,
  vectorise the corpus, stack into `np.ndarray`.
* `retrieve` — vectorise the query, `cosine_similarity(...)` against
  the corpus matrix, top-k.
* `optimize_parameters` — full grid search with MRR / Recall@5
  tracking, returns the best config + per-config log.

### `IRMetrics`
* `recall_at_k`  — `len(top_k & relevant) / len(relevant)`.
* `precision_at_k` — `hits / len(top_k)`.
* `mrr` — first reciprocal rank where the doc is relevant.

## Running

```bash
pip install -r requirements.txt
pytest tests/                             # 20 passing
jupyter notebook notebooks/unified_retrieval_comparison.ipynb
streamlit run streamlit/app.py            # web demo
```

## Standing-out work

* All three retrievers share the same `(build_index, retrieve)`
  contract so the comparison notebook can swap them in two lines.
* `TransformerRetriever` normalises the embeddings on encode, so the
  cosine similarity is a simple dot product (no division by norms in
  the hot loop).
* `Word2VecRetriever.optimize_parameters` returns a structured log so
  reviewers can see *every* config tried, not just the winner.
* The evaluator computes Recall@1, @5, @10, Precision@5, and MRR in
  one pass via `evaluate_retrieval`.

## License

Educational submission for Udacity nd101.
