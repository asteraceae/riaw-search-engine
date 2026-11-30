import json
import os
import time
from datetime import timedelta

from dotenv import load_dotenv
from flask import Flask, g, jsonify, redirect, render_template, request, session

from myapp.analytics.analytics_data import AnalyticsData
from myapp.generation.rag import ImprovedRAGGenerator, RAGGenerator
from myapp.search.preprocessing import build_terms
from myapp.search.search_engine import METHODS, SORT_OPTIONS, SearchEngine, parse_price_limit

load_dotenv()  # take environment variables from .env

RESULTS_PER_PAGE = 20

# instantiate the Flask application
app = Flask(__name__)
# random 'secret_key' is used for persisting data in secure cookie
app.secret_key = os.getenv("SECRET_KEY", "change-me")
app.config["SESSION_COOKIE_NAME"] = os.getenv("SESSION_COOKIE_NAME", "IRWA_SEARCH_ENGINE")
app.permanent_session_lifetime = timedelta(days=365)  # the visitor cookie lasts one year

# paths of the data (relative to this file)
path = os.path.dirname(os.path.realpath(__file__))
raw_path = os.path.join(path, os.getenv("DATA_FILE_PATH", "data/fashion_products_dataset.json"))
processed_path = os.path.join(path, "data/processed_corpus.jsonl")

# instantiate our search engine (builds the index once)
search_engine = SearchEngine(raw_path, processed_path)
# instantiate our in memory persistence
analytics_data = AnalyticsData()
# instantiate the RAG generators (baseline of the template and our improved version)
rag_baseline = RAGGenerator()
rag_improved = ImprovedRAGGenerator()

# product images are only in the raw dataset
with open(raw_path) as f:
    images = {doc["pid"]: doc.get("images") or [] for doc in json.load(f)}

# results and summaries of each search, so we can show more pages and come back to the results
search_cache = {}  # search_id -> output of search_engine.search
summary_cache = {}  # (search_id, mode) -> summary text


# ---------------------------------------------------------------------- tracking of every request

@app.before_request
def before_request():
    """Start the timer and find (or create) the physical session of the visitor."""
    g.start = time.time()
    g.session_id = None
    if request.endpoint != "static":
        g.session_id = analytics_data.get_session(session, request.remote_addr, request.headers.get("User-Agent"))


@app.after_request
def after_request(response):
    """Store the HTTP request in the analytics (not the static files: css, images)."""
    if request.endpoint != "static":
        duration_ms = round((time.time() - g.start) * 1000, 1)
        analytics_data.save_request(g.session_id, request.method, request.path, request.endpoint,
                                    response.status_code, duration_ms, request.referrer)
    return response


# ---------------------------------------------------------------------- pages

@app.route('/')
def index():
    """Search page: a central search box and the search options."""
    return render_template('index.html', page_title="Welcome", methods=METHODS, sort_options=SORT_OPTIONS)


def to_float(value):
    """Convert a form value to float (None if it is empty or not a number)."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


@app.route('/search', methods=['GET', 'POST'])
def search_form_post():
    """
    Search action: read the query and the options, call the search engine and show the results page.
    If the request has a search_id that we know (next page, or "back to results"), we reuse those results.
    """
    params = request.values
    page = max(int(params.get("page", 1)), 1)
    search_id = params.get("search_id", type=int)

    if search_id in search_cache:
        # the user comes back to the results page: close the open click (backup for the dwell time)
        analytics_data.close_open_click(g.session_id)
        output = search_cache[search_id]
        query = analytics_data.queries[search_id]["query"]
        options = analytics_data.queries[search_id]["filters"]
    else:
        query = params.get("search-query", "").strip()
        if query == "":
            return redirect("/")
        options = {
            "method": params.get("method", "our_score"),
            "sort": params.get("sort", "relevance"),
            "in_stock_only": params.get("in_stock_only") == "on",
            "min_rating": to_float(params.get("min_rating")),
            "max_price": to_float(params.get("max_price")),
        }
        if options["method"] not in METHODS:
            options["method"] = "our_score"
        query_terms = build_terms(parse_price_limit(query)[1])  # the terms of the query, for the mission
        search_id = analytics_data.save_query(g.session_id, query, query_terms, options["method"], options)
        output = search_engine.search(query, search_id, method=options["method"], sort=options["sort"],
                                      in_stock_only=options["in_stock_only"], min_rating=options["min_rating"],
                                      max_price=options["max_price"])
        analytics_data.save_query_results(search_id, len(output["results"]), output["relaxed"], output["time_ms"])
        search_cache[search_id] = output
        session['last_search_query'] = query

    results = output["results"]
    first = (page - 1) * RESULTS_PER_PAGE
    page_results = results[first:first + RESULTS_PER_PAGE]
    num_pages = (len(results) + RESULTS_PER_PAGE - 1) // RESULTS_PER_PAGE

    return render_template('results.html', page_title="Results", query=query, results_list=page_results,
                           found_counter=len(results), output=output, search_id=search_id, page=page,
                           num_pages=num_pages, options=options, methods=METHODS, sort_options=SORT_OPTIONS)


@app.route('/api/summary', methods=['GET'])
def summary():
    """
    RAG summary of the results (called by JavaScript from the results page, so the results appear
    immediately and the summary arrives when the LLM answers). mode = "improved" (default) or "baseline".
    """
    search_id = request.args.get("search_id", type=int)
    mode = request.args.get("mode", "improved")
    if search_id not in search_cache:
        return jsonify({"summary": "Unknown search."}), 404
    if (search_id, mode) not in summary_cache:
        output = search_cache[search_id]
        query = analytics_data.queries[search_id]["query"]
        if mode == "baseline":
            text = rag_baseline.generate_response(query, output["results"])
        else:
            text = rag_improved.generate_response(query, output["results"], output)
        summary_cache[(search_id, mode)] = text
    return jsonify({"summary": summary_cache[(search_id, mode)], "mode": mode})


@app.route('/doc_details', methods=['GET'])
def doc_details():
    """Document details page: all the information of the product. Also stores the click."""
    pid = request.args.get("pid")
    if pid not in search_engine.products:
        return render_template('doc_details.html', page_title="Not found", product=None), 404
    search_id = request.args.get("search_id", type=int)
    rank = request.args.get("rank", type=int)

    click_id = None
    if search_id in analytics_data.queries:
        click_id = analytics_data.save_click(g.session_id, search_id, pid, rank, "details")

    product = search_engine.products[pid]
    row = search_engine.docs.loc[pid]
    extra = {"Category": row["category"], "Sub-category": row["sub_category"], "Seller": row["seller"],
             "Brand": product["brand"]}
    return render_template('doc_details.html', page_title=product["title"], product=product, pid=pid,
                           extra=extra, images=images.get(pid, []), click_id=click_id, search_id=search_id,
                           rank=rank)


@app.route('/goto', methods=['GET'])
def goto():
    """Click on the link to the original website: store the click and redirect."""
    pid = request.args.get("pid")
    if pid not in search_engine.products:
        return redirect("/")
    search_id = request.args.get("search_id", type=int)
    if search_id in analytics_data.queries:
        analytics_data.save_click(g.session_id, search_id, pid, request.args.get("rank", type=int), "external")
    return redirect(search_engine.products[pid]["url"])


@app.route('/track/dwell', methods=['POST'])
def track_dwell():
    """The document page sends the time that the user spent on it when the user leaves (navigator.sendBeacon)."""
    data = request.get_json(force=True, silent=True) or {}
    click_id = data.get("click_id")
    seconds = data.get("seconds")
    if isinstance(click_id, int) and isinstance(seconds, (int, float)):
        analytics_data.save_dwell_time(click_id, seconds)
    return ("", 204)


@app.route('/stats', methods=['GET'])
def stats():
    """Quick list of the clicked documents (template page)."""
    docs = []
    for pid, count in analytics_data.fact_clicks.items():
        product = search_engine.products[pid]
        docs.append({"pid": pid, "title": product["title"], "description": product["description"][:200],
                     "count": count})
    docs.sort(key=lambda doc: doc["count"], reverse=True)
    return render_template('stats.html', page_title="Stats", clicks_data=docs)


@app.route('/dashboard', methods=['GET'])
def dashboard():
    """Analytics dashboard: key indicators, charts and tables."""
    titles = {pid: analytics_data_title(pid) for pid in analytics_data.fact_clicks}
    data = analytics_data.dashboard_data(titles)
    return render_template('dashboard.html', page_title="Dashboard", data=data)


def analytics_data_title(pid):
    """Title of a product (for the dashboard tables)."""
    return search_engine.products[pid]["title"] if pid in search_engine.products else pid


if __name__ == "__main__":
    app.run(port=8088, host="0.0.0.0", threaded=False, debug=os.getenv("DEBUG") == "True")
