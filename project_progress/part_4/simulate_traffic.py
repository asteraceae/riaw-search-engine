"""
Simulate visitors of the web app, to fill the analytics dashboard with example data.

The script uses the real routes of the app (Flask test client): every search, click and dwell time goes through
the same code as for a real user. Only the users are simulated: their queries, browsers and clicks are random
(with a fixed seed, so every run gives the same data). We replace the clock of the analytics to spread the visits
over 7 days.

Run from the repository root:
    python project_progress/part_4/simulate_traffic.py           # print the key indicators
    python project_progress/part_4/simulate_traffic.py --serve   # then open http://127.0.0.1:8088/dashboard
"""
import json
import os
import random
import re
import sys
from datetime import datetime, timedelta

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import web_app  # noqa: E402  (builds the search engine)

random.seed(42)

# browsers of the simulated visitors (User-Agent header) and how often they appear
USER_AGENTS = [
    ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36", 30),
    ("Mozilla/5.0 (Macintosh; Intel Mac OS X 14_1) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.1 Safari/605.1.15", 12),
    ("Mozilla/5.0 (X11; Linux x86_64; rv:121.0) Gecko/20100101 Firefox/121.0", 8),
    ("Mozilla/5.0 (iPhone; CPU iPhone OS 17_1 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.1 Mobile/15E148 Safari/604.1", 18),
    ("Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Mobile Safari/537.36", 20),
    ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36 Edg/120.0", 7),
    ("Mozilla/5.0 (iPad; CPU OS 17_1 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.1 Mobile/15E148 Safari/604.1", 5),
]

# missions: sequences of queries with the same goal (a user often starts vague and adds words)
MISSIONS = [
    ["shoes", "men shoes", "men running shoes"],
    ["kurta", "women cotton kurta", "women cotton kurta under 500"],
    ["black tshirt", "women black round neck tshirt"],
    ["denim jacket", "women blue denim jacket"],
    ["men casual shirt", "men cotton casual shirt"],
    ["men slim jeans blue"],
    ["women full sleeve sweatshirt cotton"],
    ["track pants men", "men track pants cotton"],
    ["women sports bra"],
    ["polo tshirt men"],
    ["women leggings"],
    ["socks pack"],
    ["hoodie", "men hooded sweatshirt"],
    ["laptop"],
    ["women printed kurta under 400"],
]

# the simulated time (the analytics read it through analytics_data.now)
clock = [datetime(2026, 11, 20, 9, 0)]
web_app.analytics_data.now = lambda: clock[0]


def wait(seconds):
    """Move the simulated clock forward."""
    clock[0] = clock[0] + timedelta(seconds=seconds)


def choose_rank(num_results):
    """Position bias: the first results get more clicks (probability proportional to 1 / rank)."""
    ranks = list(range(1, min(num_results, 20) + 1))
    weights = [1 / r for r in ranks]
    return random.choices(ranks, weights=weights)[0]


def run_session(client, user_agent):
    """One sit-down of a visitor: 1 or 2 missions, with some clicks on the results."""
    headers = {"User-Agent": user_agent}
    client.get("/", headers=headers)
    for mission in random.sample(MISSIONS, k=random.choice([1, 1, 2])):
        for query in mission:
            wait(random.randint(5, 40))
            method = random.choices(["our_score", "bm25", "tfidf"], weights=[70, 15, 15])[0]
            response = client.get("/search", query_string={"search-query": query, "method": method}, headers=headers)
            match = re.search(r"search_id=(\d+)", response.get_data(as_text=True))
            found = re.search(r"Found <strong>(\d+)", response.get_data(as_text=True))
            num_results = int(found.group(1)) if found else 0
            if match is None or num_results == 0:
                continue
            search_id = int(match.group(1))
            # 0, 1 or 2 clicks; more clicks on the last (most specific) query of the mission
            num_clicks = random.choice([0, 1, 1, 2]) if query == mission[-1] else random.choice([0, 0, 1])
            output = web_app.search_cache[search_id]
            for _ in range(num_clicks):
                wait(random.randint(3, 20))
                rank = choose_rank(num_results)
                pid = output["results"][rank - 1].pid
                if random.random() < 0.15:
                    client.get("/goto", query_string={"pid": pid, "search_id": search_id, "rank": rank}, headers=headers)
                    continue
                client.get("/doc_details", query_string={"pid": pid, "search_id": search_id, "rank": rank}, headers=headers)
                seconds = min(random.lognormvariate(3.5, 0.9), 900)  # median about 33 seconds
                wait(seconds)
                click_id = web_app.analytics_data.next_click_id - 1
                client.post("/track/dwell", data=json.dumps({"click_id": click_id, "seconds": seconds}), headers=headers)
                client.get("/search", query_string={"search_id": search_id}, headers=headers)  # back to the results
        if random.random() < 0.3:
            client.get("/dashboard", headers=headers)


def main():
    visitors = []
    for day in range(7):
        for _ in range(random.randint(4, 8)):
            # hour of the visit: more visits in the evening
            hour = random.choices(range(8, 24), weights=[1, 2, 2, 3, 3, 2, 2, 3, 3, 3, 4, 6, 7, 6, 4, 2])[0]
            clock[0] = datetime(2026, 11, 20 + day, hour, random.randint(0, 59))
            if len(visitors) > 0 and random.random() < 0.25:
                client, user_agent = random.choice(visitors)  # returning visitor (same cookie)
            else:
                user_agent = random.choices([u for u, w in USER_AGENTS], weights=[w for u, w in USER_AGENTS])[0]
                client = web_app.app.test_client()
                visitors.append((client, user_agent))
            run_session(client, user_agent)

    data = web_app.analytics_data.dashboard_data({})
    for name, value in data["kpi"].items():
        print("{:28s} {}".format(name, value))

    # save the tables (for the report)
    out_dir = os.path.join(os.path.dirname(__file__), "output")
    sessions, requests, queries, clicks, missions = web_app.analytics_data.get_tables()
    sessions.drop(columns=["user_agent"]).to_csv(os.path.join(out_dir, "sim_sessions.csv"), index=False)
    requests.to_csv(os.path.join(out_dir, "sim_requests.csv"), index=False)
    queries.to_csv(os.path.join(out_dir, "sim_queries.csv"), index=False)
    clicks.to_csv(os.path.join(out_dir, "sim_clicks.csv"), index=False)
    missions.to_csv(os.path.join(out_dir, "sim_missions.csv"), index=False)

    if "--serve" in sys.argv:
        web_app.analytics_data.now = datetime.now  # real time again for the new requests
        web_app.app.run(port=8088, host="127.0.0.1", threaded=False)


if __name__ == "__main__":
    main()
