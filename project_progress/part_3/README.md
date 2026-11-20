# Part 3 - Ranking and Filtering

Deadline: **20/11/2026, 23:59**. Tag: `IRWA-2026-part-3`.

## Contents

| Path | Description |
|---|---|
| `part_3.ipynb` | Retrieval pipeline (AND search + ranking), comparison of the four ranking methods, word2vec top-20 lists, evaluation and discussion. Executed, outputs included. |
| `../../myapp/search/algorithms.py` | Part 2 index and AND search, plus the Part 3 rankings: `rank_tfidf_cosine` (with `compute_doc_norms`), `rank_bm25` and `rank_our_score`. |
| `../../myapp/search/word2vec_ranking.py` | word2vec training on our corpus, text vectors (average of word vectors) and `rank_word2vec`. |
| `../../myapp/search/evaluation.py` | Evaluation metrics from Part 2. |
| `output/expert_labels.csv` | Our relevance labels: the Part 2 labels plus every document in the top 20 of any method (all matching documents for Q4 and Q5). |
| `output/top20_all_methods.csv` | Top 20 of every method for every test query. |
| `output/word2vec_top20.csv` | Top 20 of word2vec + cosine for every test query. |
| `output/*metrics*.csv`, `output/overlap_and_length_top10.csv` | Evaluation tables and the comparison of the rankings. |
| `figures/methods_comparison.png` | MAP@10 and NDCG@10 of each method. |

## Setup

Same as Part 1 and Part 2 (Python 3.12, `pip install -r requirements.txt` from the repository root).
Part 3 adds `gensim` (word2vec) to `requirements.txt`.

## How to reproduce

1. Run the Part 1 notebook once so that `data/processed_corpus.jsonl` exists, and put
   `validation_labels.csv` in `data/`.
2. Open `part_3.ipynb` in Jupyter or VS Code and run all cells, or from the repository root:
   ```bash
   jupyter nbconvert --to notebook --execute --inplace project_progress/part_3/part_3.ipynb
   ```
   A full run takes about 30 seconds. The word2vec model is trained with `workers=1` and `seed=42`, so
   every run gives the same vectors and the same results.

## Using the rankings in code

```python
from myapp.search.preprocessing import load_processed_corpus, build_terms
from myapp.search.algorithms import create_index_tfidf, search_and, rank_bm25

docs = load_processed_corpus("data/processed_corpus.jsonl")
index, tf, df, idf = create_index_tfidf(docs)
doc_lengths = {pid: len(terms) for pid, terms in zip(docs["pid"], docs["all_terms"])}

query_terms = build_terms("men running shoes")
results = rank_bm25(query_terms, search_and(query_terms, index), index, df, doc_lengths)  # list of [score, pid]
```

## Ranking methods

All the methods rank the same documents: the ones that contain all the query terms (AND).

- **TF-IDF + cosine similarity:** tf = count / length of the document's count vector, idf = ln(N / df);
  score = cosine between the tf-idf vectors of the query and of the document (Part 2 used only the dot product).
- **BM25:** score = Σ idf(t) · f(t,d) · (k1 + 1) / (f(t,d) + k1 · (1 − b + b · |d| / avgdl)),
  idf(t) = ln(1 + (N − df + 0.5) / (df + 0.5)), k1 = 1.2, b = 0.75.
- **Our score:** 0.5 · (BM25 / best BM25 of the query) + 0.3 · (fraction of query terms in the title)
  + 0.15 · (rating − 1) / 4 + 0.05 · discount / 100, divided by 2 if the product is out of stock.
  A missing rating gets the average rating of the corpus; a missing discount counts as 0.
- **word2vec + cosine:** word2vec trained on our corpus (100 dimensions, window 5, min_count 2,
  10 epochs, title / description / product_details terms as sentences). A text vector is the average of
  the vectors of its terms; score = cosine between the query vector and the document vector.

## Evaluation

The metrics of Part 2 at K = 10, on the two validation queries (`validation_labels.csv`) and on our five
test queries from Part 2. For the test queries we added to the Part 2 labels every document in the top 20
of any method, judged with the same rules as in Part 2:

| id | query | relevant if |
|---|---|---|
| Q1 | `men cotton casual shirt` | a men's casual shirt in cotton or a cotton blend |
| Q2 | `women black round neck tshirt` | a women's round-neck t-shirt whose only colour is black |
| Q3 | `women cotton kurta` | a single women's kurta (not a kurta set) in cotton or a cotton blend |
| Q4 | `women blue denim jacket` | a women's jacket in denim (fabric or type) and in a shade of blue |
| Q5 | `men running shoes` | running shoes for men |

Relevance labels were proposed with AI assistance based on the available product information, following
the rules above. Q4 (27 results) and Q5 (76 results) are fully judged; for the other queries recall is
computed against the judged documents only.
