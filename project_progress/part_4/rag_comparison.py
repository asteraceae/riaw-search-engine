"""
Compare the baseline RAG of the template with our improved RAG on the same search results.

Both generators receive the results of our search engine (our score), so the only difference is the RAG part.
The answers are saved in project_progress/part_4/output/rag_comparison.json and rag_comparison.md.
With GROQ_API_KEY in the .env file, the script calls the LLM. Without a key, it saves only the prompts that each
version sends to the LLM and the result of the checks that do not need the LLM.

Run from the repository root:
    python project_progress/part_4/rag_comparison.py
"""
import json
import os
import sys
import time

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, ROOT)
from myapp.generation.rag import ImprovedRAGGenerator, RAGGenerator  # noqa: E402
from myapp.search.search_engine import SearchEngine  # noqa: E402

# each query tests one weakness of the baseline
QUERIES = [
    ("men running shoes", "normal query (Part 2 test query Q5)"),
    ("women cotton kurta under 500", "price constraint: the baseline does not see the prices"),
    ("women black round neck tshirt", "the baseline does not see the rating, the price and the stock"),
    ("women sports bra", "no product contains all the words (relaxed search)"),
    ("laptop", "no result at all"),
]


def has_key():
    """True if the .env file has a real Groq key."""
    key = os.environ.get("GROQ_API_KEY", "")
    return key != "" and not key.startswith("<")


def main():
    engine = SearchEngine(os.path.join(ROOT, "data/fashion_products_dataset.json"),
                          os.path.join(ROOT, "data/processed_corpus.jsonl"))
    baseline = RAGGenerator()
    improved = ImprovedRAGGenerator()

    use_llm = has_key()
    if not use_llm:
        print("No GROQ_API_KEY: saving only the prompts and the checks that do not need the LLM.")

    rows = []
    for query, reason in QUERIES:
        output = engine.search(query, search_id=0)
        results = output["results"]
        baseline_prompt = baseline.PROMPT_TEMPLATE.format(
            retrieved_results="\n".join([f"- PID: {r.pid}, Title: {r.title}" for r in results[:20]]), user_query=query)
        improved_messages = improved.build_messages(query, results, output, 10)
        if not use_llm:
            rows.append({
                "query": query,
                "reason": reason,
                "num_results": len(results),
                "relaxed": output["relaxed"],
                "max_price": output["max_price"],
                "baseline_prompt_products": baseline_prompt.split("## Retrieved Products:")[1].split("## User Request:")[0].strip(),
                "improved_prompt_user_message": improved_messages[1]["content"],
                "improved_answer_without_llm": improved.generate_response(query, results, output) if len(results) == 0 else None,
            })
            continue
        start = time.time()
        answer_baseline = baseline.generate_response(query, results)
        time_baseline = time.time() - start
        start = time.time()
        answer_improved = improved.generate_response(query, results, output)
        time_improved = time.time() - start
        rows.append({
            "query": query,
            "reason": reason,
            "num_results": len(results),
            "relaxed": output["relaxed"],
            "top3": [[r.pid, r.title, r.selling_price, r.average_rating] for r in results[:3]],
            "baseline": answer_baseline,
            "baseline_invented_pids": improved.check_pids(answer_baseline, results[:20]),
            "baseline_seconds": round(time_baseline, 2),
            "improved": answer_improved,
            "improved_seconds": round(time_improved, 2),
        })
        print("=" * 80)
        print(query, "-", reason, "-", len(results), "results")
        print("--- baseline:\n" + answer_baseline)
        print("--- improved:\n" + answer_improved)
        time.sleep(2)  # stay under the rate limit of the free Groq plan

    out_dir = os.path.join(os.path.dirname(__file__), "output")
    if not use_llm:
        # test of the PID check with a made-up answer that cites a product that was not retrieved
        results = engine.search("men running shoes", search_id=0)["results"]
        fake_answer = "Best product: ABCDEFGHIJKLMNOP - Running Shoes For Men (999 INR, rating 4.5/5)"
        rows.append({"pid_check_test": {"answer": fake_answer,
                                        "invented_pids": improved.check_pids(fake_answer, results[:10])}})
        with open(os.path.join(out_dir, "rag_prompts.json"), "w") as f:
            json.dump(rows, f, indent=2, ensure_ascii=False)
        print(json.dumps(rows, indent=2, ensure_ascii=False)[:3000])
        return
    with open(os.path.join(out_dir, "rag_comparison.json"), "w") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
    with open(os.path.join(out_dir, "rag_comparison.md"), "w") as f:
        f.write("# Baseline RAG vs improved RAG\n\nModel: {}\n\n".format(os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")))
        for row in rows:
            f.write("## {}\n\n{} — {} results{}\n\n".format(
                row["query"], row["reason"], row["num_results"], " (relaxed search)" if row["relaxed"] else ""))
            f.write("**Baseline:**\n\n```\n{}\n```\n\n**Improved:**\n\n```\n{}\n```\n\n".format(
                row["baseline"], row["improved"]))


if __name__ == "__main__":
    main()
