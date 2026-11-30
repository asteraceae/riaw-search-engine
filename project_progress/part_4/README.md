# Part 4 - RAG, User Interface and Web Analytics

Deadline: **30/11/2026, 23:59** (moved from 29/11 by the instructor). Tag: `IRWA-2026-part-4`.

## Contents

| Path | Description |
|---|---|
| `../../web_app.py` | Flask app: search page, results page, document details page, RAG summary, click and dwell tracking, dashboard. |
| `../../myapp/search/search_engine.py` | Search engine of the web app: index built once at start-up, AND search with a relaxed fallback, price limit read from the query, filters, sort options, 3 ranking methods. |
| `../../myapp/generation/rag.py` | `RAGGenerator` (baseline of the template) and `ImprovedRAGGenerator` (our 3 improvements). |
| `../../myapp/analytics/analytics_data.py` | In-memory analytics (star schema): sessions, missions, requests, queries, clicks, and the dashboard indicators. |
| `../../templates/` | HTML pages (Bootstrap 4, Chart.js for the dashboard). |
| `simulate_traffic.py` | Simulated visitors that use the real routes, to fill the dashboard with example data. |
| `rag_comparison.py` | Baseline vs improved RAG on 5 queries, with the same search results (with a Groq key: the answers; without: the prompts and the checks). |
| `output/sim_*.csv` | The analytics tables after the simulation. |
| `output/rag_comparison.json`, `.md` | Answers of the baseline and the improved RAG for the 5 queries (model `openai/gpt-oss-20b`). |
| `output/rag_prompts.json` | What each RAG version sends to the LLM for the 5 queries. |
| `figures/` | Screenshots of the web app and the dashboard. |

## How to run the web app

1. Set up the environment as in the root `README.md` (`pip install -r requirements.txt`) and put
   `fashion_products_dataset.json` in `data/`.
2. Copy `.env.example` to `.env`. For the RAG summary, put a Groq API key on the `GROQ_API_KEY` line
   (free at https://console.groq.com/keys). We use the model `openai/gpt-oss-20b` (`GROQ_MODEL`), because the
   default model of the template, `llama-3.1-8b-instant`, is no longer available on Groq. Without a key, the app works but the summary box shows
   "RAG is not available".
3. From the repository root:
   ```bash
   python web_app.py
   ```
   The first start creates `data/processed_corpus.jsonl` if it does not exist (same pre-processing as
   Part 1). Then the start-up takes about 10 seconds (index, norms and product information).
4. Open http://127.0.0.1:8088/ . The dashboard is at http://127.0.0.1:8088/dashboard .

## Options of the search

- **Ranking method** (search options on the search page): our score (default, best method of Part 3),
  BM25 or TF-IDF + cosine. word2vec is not in the web app because the model needs about 16 seconds of
  training at start-up and it was not better than our score in Part 3.
- **Sort:** relevance, price (low to high, high to low), rating, discount.
- **Filters:** minimum rating, maximum price, only products in stock. A price limit in the query
  ("kurta under 500", "shoes below 1,000") is also used as a filter.
- If no product contains all the query words, the engine shows the products that contain the most query
  words, with a warning.

## Analytics

The data is kept in memory, so it is lost when the app stops (allowed by the brief; no database).
To see the dashboard with example data:
```bash
python project_progress/part_4/simulate_traffic.py --serve
```
This creates 7 days of simulated visits (fixed seed) through the real routes, saves the tables in
`output/`, and then starts the app on port 8088 with this data.

Optional: set `GEOLOCATION=1` in `.env` to get the country and city of public IP addresses from the free
ip-api.com service. It is off by default, and local addresses (127.0.0.1) have no location.

## RAG comparison

```bash
python project_progress/part_4/rag_comparison.py
```
With a Groq key it writes `output/rag_comparison.json` and `.md` (baseline and improved answers). Without a
key it writes `output/rag_prompts.json`.
