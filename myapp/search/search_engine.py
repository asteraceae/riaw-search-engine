import json
import os
import re
import time
from collections import defaultdict

import pandas as pd

from myapp.search.algorithms import (compute_doc_norms, create_index_tfidf, rank_bm25, rank_tfidf_cosine,
                                     search_and)
from myapp.search.objects import ResultItem
from myapp.search.preprocessing import build_terms, load_processed_corpus, preprocess_corpus

# the ranking methods that the user can choose in the web app
METHODS = {
    "our_score": "Our score (BM25 + title + rating + discount + stock)",
    "bm25": "BM25",
    "tfidf": "TF-IDF + cosine similarity",
}

# the ways to sort the results
SORT_OPTIONS = {
    "relevance": "Relevance",
    "price_asc": "Price: low to high",
    "price_desc": "Price: high to low",
    "rating": "Rating",
    "discount": "Discount",
}


def parse_price_limit(query):
    """
    Find a maximum price in the query, for example "shirt under 500" or "kurta below 1,000 rs".
    Our pre-processing removes numbers and "under" is a stop word, so without this the limit would be lost.

    Returns:
    max_price -- the price limit as a float, or None
    clean_query -- the query without the price part
    """
    pattern = r"\b(under|below|less than|cheaper than|max|upto|up to)\s*(rs\.?|inr|₹)?\s*([0-9][0-9,]*)\s*(rs\.?|inr|rupees)?"
    match = re.search(pattern, query, flags=re.IGNORECASE)
    if match is None:
        return None, query
    max_price = float(match.group(3).replace(",", ""))
    clean_query = (query[:match.start()] + " " + query[match.end():]).strip()
    return max_price, clean_query


def search_relaxed(query_terms, index):
    """
    Used when the AND search finds nothing: return the documents that contain the largest number of query terms.
    For example, for "women sports bra" no document contains the 3 terms, but many contain 2 of them.

    Returns:
    docs -- set of pids
    matched -- number of query terms that each returned document contains
    """
    counts = defaultdict(int)
    for term in set(query_terms):
        if term in index:
            for posting in index[term]:
                counts[posting[0]] += 1
    if len(counts) == 0:
        return set(), 0
    matched = max(counts.values())
    docs = set([pid for pid, count in counts.items() if count == matched])
    return docs, matched


class SearchEngine:
    """
    The search engine of the web app.
    We build everything once when the app starts (index, norms, lengths, product info),
    so each search only does the AND search and the ranking.
    """

    def __init__(self, raw_path, processed_path):
        """
        Argument:
        raw_path -- path of fashion_products_dataset.json
        processed_path -- path of processed_corpus.jsonl (we create it if it does not exist)
        """
        start = time.time()
        if os.path.exists(processed_path):
            self.docs = load_processed_corpus(processed_path)
        else:
            # same pre-processing as in Part 1, so the web app does not need the notebook
            print("Pre-processing the corpus (only the first time)...")
            with open(raw_path) as f:
                raw_docs = json.load(f)
            self.docs = preprocess_corpus(raw_docs)
            self.docs.to_json(processed_path, orient="records", lines=True)

        self.index, self.tf, self.df, self.idf = create_index_tfidf(self.docs)
        self.doc_norms = compute_doc_norms(self.index, self.tf, self.idf)
        self.doc_lengths = {pid: len(terms) for pid, terms in zip(self.docs["pid"], self.docs["all_terms"])}
        self.mean_rating = self.docs["average_rating"].mean()

        # product information as plain dictionaries: much faster than docs.loc[pid] inside the ranking loop
        self.products = {}
        for row in self.docs.itertuples():
            self.products[row.pid] = {
                "title": " ".join(row.title.split()),  # some titles have double non-breaking spaces
                "title_terms": set(row.title_terms),
                "description": row.description if isinstance(row.description, str) else "",
                "brand": row.brand_full.title() if isinstance(row.brand_full, str) else row.brand,  # full brand name (Part 1)
                "sub_category": row.sub_category,
                "selling_price": None if pd.isna(row.selling_price) else row.selling_price,
                "actual_price": None if pd.isna(row.actual_price) else row.actual_price,
                "discount": None if pd.isna(row.discount) else row.discount,
                "average_rating": None if pd.isna(row.average_rating) else row.average_rating,
                "out_of_stock": bool(row.out_of_stock),
                "url": row.url,
                "product_details": row.product_details if isinstance(row.product_details, dict) else {},
            }
        print("Search engine ready: {} documents, {} terms, {:.1f} s".format(
            len(self.docs), len(self.index), time.time() - start))

    def rank_our_score(self, query_terms, docs):
        """
        Same formula as rank_our_score of Part 3 (myapp/search/algorithms.py), but it reads the product
        information from self.products instead of the DataFrame, which makes it about 10 times faster.
        score = 0.5 * text + 0.3 * title + 0.15 * rating + 0.05 * discount, divided by 2 if out of stock.
        """
        bm25_scores = rank_bm25(query_terms, docs, self.index, self.df, self.doc_lengths)
        if len(bm25_scores) == 0:
            return []
        best_bm25 = bm25_scores[0][0]
        unique_terms = set(query_terms)

        doc_scores = []
        for bm25, pid in bm25_scores:
            product = self.products[pid]
            text = bm25 / best_bm25
            title = len(unique_terms & product["title_terms"]) / len(unique_terms)
            rating = product["average_rating"]
            if rating is None:
                rating = self.mean_rating
            rating = (rating - 1) / 4
            discount = product["discount"]
            if discount is None:
                discount = 0
            discount = discount / 100
            score = 0.5 * text + 0.3 * title + 0.15 * rating + 0.05 * discount
            if product["out_of_stock"]:
                score = score / 2
            doc_scores.append([score, pid])
        doc_scores.sort(reverse=True)
        return doc_scores

    def rank(self, query_terms, docs, method):
        """Call the ranking method chosen by the user. Returns a list of [score, pid]."""
        if method == "bm25":
            return rank_bm25(query_terms, docs, self.index, self.df, self.doc_lengths)
        if method == "tfidf":
            return rank_tfidf_cosine(query_terms, docs, self.index, self.tf, self.idf, self.doc_norms)
        return self.rank_our_score(query_terms, docs)

    def search(self, search_query, search_id, method="our_score", in_stock_only=False, min_rating=None,
               max_price=None, sort="relevance", top_k=None):
        """
        The general search function of the web app.

        Argument:
        search_query -- the text that the user wrote
        search_id -- id of the search (from the analytics), added to the result links to track the clicks
        method -- "our_score", "bm25" or "tfidf"
        in_stock_only -- if True, remove the out-of-stock products
        min_rating -- remove the products with a lower average rating (products without a rating are removed too)
        max_price -- remove the products with a higher selling price (if None, we look for it in the query)
        sort -- "relevance", "price_asc", "price_desc", "rating" or "discount"
        top_k -- return only the first top_k results (None = all)

        Returns:
        a dictionary with the results (list of ResultItem) and information about the search
        """
        start = time.time()

        # 1. price limit written in the query ("under 500")
        price_from_query, clean_query = parse_price_limit(search_query)
        if max_price is None:
            max_price = price_from_query

        # 2. same pre-processing as the documents
        query_terms = build_terms(clean_query)

        # 3. conjunctive search; if it finds nothing, relaxed search (most query terms)
        docs = search_and(query_terms, self.index)
        relaxed = False
        matched_terms = len(set(query_terms))
        if len(docs) == 0 and len(query_terms) > 1:
            docs, matched_terms = search_relaxed(query_terms, self.index)
            relaxed = len(docs) > 0

        # 4. ranking
        ranking = self.rank(query_terms, docs, method)

        # 5. filters
        filtered = []
        for score, pid in ranking:
            product = self.products[pid]
            if in_stock_only and product["out_of_stock"]:
                continue
            if min_rating is not None and (product["average_rating"] is None or product["average_rating"] < min_rating):
                continue
            if max_price is not None and (product["selling_price"] is None or product["selling_price"] > max_price):
                continue
            filtered.append([score, pid])

        # 6. other sort orders (sorted() keeps the relevance order for equal values)
        if sort == "price_asc":
            filtered = sorted(filtered, key=lambda x: self.products[x[1]]["selling_price"] or 0)
        elif sort == "price_desc":
            filtered = sorted(filtered, key=lambda x: self.products[x[1]]["selling_price"] or 0, reverse=True)
        elif sort == "rating":
            filtered = sorted(filtered, key=lambda x: self.products[x[1]]["average_rating"] or 0, reverse=True)
        elif sort == "discount":
            filtered = sorted(filtered, key=lambda x: self.products[x[1]]["discount"] or 0, reverse=True)

        if top_k is not None:
            filtered = filtered[:top_k]

        # 7. result objects for the templates and the RAG
        results = []
        for position, (score, pid) in enumerate(filtered):
            results.append(self.make_result(pid, score, position + 1, search_id))

        return {
            "results": results,
            "query_terms": query_terms,
            "num_found": len(ranking),  # before the filters
            "relaxed": relaxed,
            "matched_terms": matched_terms,
            "total_terms": len(set(query_terms)),
            "max_price": max_price,
            "time_ms": round((time.time() - start) * 1000, 1),
        }

    def make_result(self, pid, score, rank, search_id):
        """Build the ResultItem shown on the results page."""
        product = self.products[pid]
        return ResultItem(
            pid=pid,
            title=product["title"],
            description=product["description"],
            brand=product["brand"],
            sub_category=product["sub_category"],
            selling_price=product["selling_price"],
            actual_price=product["actual_price"],
            discount=product["discount"],
            average_rating=product["average_rating"],
            out_of_stock=product["out_of_stock"],
            product_details=product["product_details"],
            original_url=product["url"],
            url="doc_details?pid={}&search_id={}&rank={}".format(pid, search_id, rank),
            ranking=round(score, 4),
            rank=rank,
        )
