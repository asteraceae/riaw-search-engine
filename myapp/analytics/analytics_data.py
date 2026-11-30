import ipaddress
import json
import os
import urllib.request
import uuid
from collections import Counter
from datetime import datetime, timedelta

import httpagentparser
import pandas as pd

# a physical session ends after 30 minutes without requests (a common choice in web analytics)
SESSION_TIMEOUT = timedelta(minutes=30)


def parse_user_agent(user_agent):
    """
    Get the browser, the operating system and the device type from the User-Agent header.

    Returns:
    dictionary with browser, os, device ("computer", "mobile", "tablet" or "bot")
    """
    if user_agent is None:
        user_agent = ""
    agent = httpagentparser.detect(user_agent)
    browser = agent.get("browser", {}).get("name", "Other")
    # the platform is more precise than the os (Android instead of Linux, iOS for iPhone and iPad)
    os_name = agent.get("platform", {}).get("name") or agent.get("os", {}).get("name") or "Other"

    text = user_agent.lower()
    if agent.get("bot") or "bot" in text or "curl" in text or "python" in text:
        device = "bot"
    elif "ipad" in text or "tablet" in text:
        device = "tablet"
    elif "mobile" in text or "android" in text or "iphone" in text:
        device = "mobile"
    else:
        device = "computer"
    return {"browser": browser, "os": os_name, "device": device}


# cache so we ask the location of each IP only once
_location_cache = {}


def get_location(ip):
    """
    Optional (bonus): country and city of a public IP with the free ip-api.com service.
    It is off by default; set GEOLOCATION=1 in .env to use it. Local IPs (127.0.0.1, 192.168...) have no location.
    """
    unknown = {"country": "Unknown", "city": "Unknown"}
    if os.getenv("GEOLOCATION") != "1" or ip is None:
        return unknown
    try:
        if ipaddress.ip_address(ip).is_private or ipaddress.ip_address(ip).is_loopback:
            return {"country": "Local network", "city": "Local network"}
    except ValueError:
        return unknown
    if ip not in _location_cache:
        try:
            with urllib.request.urlopen("http://ip-api.com/json/{}?fields=country,city".format(ip), timeout=2) as r:
                data = json.loads(r.read())
            _location_cache[ip] = {"country": data.get("country", "Unknown"), "city": data.get("city", "Unknown")}
        except Exception:
            _location_cache[ip] = unknown
    return _location_cache[ip]


class AnalyticsData:
    """
    In-memory persistence of the web analytics (the data is lost when the app stops).

    Star schema:
      fact tables:      requests, queries, clicks
      dimension tables: sessions (visitor context: browser, OS, device, IP, location),
                        missions (groups of queries with the same goal), documents (the corpus)
    Each fact row has the session_id; queries also have the mission_id and clicks the search_id and the pid.
    """

    def __init__(self):
        self.sessions = {}  # session_id -> dict
        self.missions = {}  # mission_id -> dict
        self.requests = []  # list of dicts
        self.queries = {}  # search_id -> dict
        self.clicks = {}  # click_id -> dict
        # template table, kept for the /stats page: pid -> number of clicks
        self.fact_clicks = {}
        self.next_search_id = 1
        self.next_click_id = 1
        self.next_mission_id = 1

    def now(self):
        """Current time. The traffic simulation script replaces this function to create data on other days."""
        return datetime.now()

    # ------------------------------------------------------------------ sessions and requests

    def get_session(self, flask_session, ip, user_agent):
        """
        Return the session_id of the current physical session, and create a new session when needed.
        The visitor_id is kept in the Flask cookie, so we can also see returning visitors.
        """
        now = self.now()
        if "visitor_id" not in flask_session:
            flask_session["visitor_id"] = uuid.uuid4().hex[:12]
            flask_session.permanent = True  # the cookie stays after the browser is closed

        session_id = flask_session.get("session_id")
        if session_id in self.sessions and now - self.sessions[session_id]["last_time"] < SESSION_TIMEOUT:
            self.sessions[session_id]["last_time"] = now
            return session_id

        # new physical session (first visit, timeout, or the app was restarted)
        session_id = uuid.uuid4().hex[:12]
        flask_session["session_id"] = session_id
        agent = parse_user_agent(user_agent)
        location = get_location(ip)
        self.sessions[session_id] = {
            "session_id": session_id,
            "visitor_id": flask_session["visitor_id"],
            "start_time": now,
            "last_time": now,
            "ip": ip,
            "browser": agent["browser"],
            "os": agent["os"],
            "device": agent["device"],
            "country": location["country"],
            "city": location["city"],
            "user_agent": user_agent,
        }
        return session_id

    def save_request(self, session_id, method, path, endpoint, status, duration_ms, referrer):
        """Store one HTTP request (called after every request)."""
        self.requests.append({
            "session_id": session_id,
            "time": self.now(),
            "method": method,
            "path": path,
            "endpoint": endpoint,
            "status": status,
            "duration_ms": duration_ms,
            "referrer": referrer,
        })

    # ------------------------------------------------------------------ queries and missions

    def get_mission(self, session_id, query_terms):
        """
        Logical session (mission): a query belongs to the same mission as the previous query of the session
        if they have at least 1 term in common (for example "men shoes" -> "men running shoes").
        Otherwise it starts a new mission.
        """
        session_queries = [q for q in self.queries.values() if q["session_id"] == session_id]
        if len(session_queries) > 0:
            last = session_queries[-1]
            if len(set(last["query_terms"]) & set(query_terms)) > 0:
                self.missions[last["mission_id"]]["num_queries"] += 1
                return last["mission_id"]

        mission_id = self.next_mission_id
        self.next_mission_id += 1
        self.missions[mission_id] = {"mission_id": mission_id, "session_id": session_id,
                                     "start_time": self.now(), "first_query": " ".join(query_terms), "num_queries": 1}
        return mission_id

    def save_query(self, session_id, query, query_terms, method, filters):
        """Store a query before the search. Returns its search_id (added to the result links)."""
        search_id = self.next_search_id
        self.next_search_id += 1
        order = len([q for q in self.queries.values() if q["session_id"] == session_id]) + 1
        self.queries[search_id] = {
            "search_id": search_id,
            "session_id": session_id,
            "mission_id": self.get_mission(session_id, query_terms),
            "time": self.now(),
            "query": query,
            "query_terms": query_terms,
            "num_terms": len(query.split()),
            "order_in_session": order,  # 1 = first query of the session
            "method": method,
            "filters": filters,
            "num_results": None,
            "relaxed": False,
            "time_ms": None,
        }
        return search_id

    def save_query_results(self, search_id, num_results, relaxed, time_ms):
        """Add the result information to a query after the search."""
        self.queries[search_id]["num_results"] = num_results
        self.queries[search_id]["relaxed"] = relaxed
        self.queries[search_id]["time_ms"] = time_ms

    # ------------------------------------------------------------------ clicks and dwell time

    def save_click(self, session_id, search_id, pid, rank, click_type):
        """
        Store a click on a result. click_type is "details" (our document page) or "external" (original website).
        Returns the click_id.
        """
        click_id = self.next_click_id
        self.next_click_id += 1
        self.clicks[click_id] = {
            "click_id": click_id,
            "session_id": session_id,
            "search_id": search_id,
            "query": self.queries[search_id]["query"] if search_id in self.queries else None,
            "pid": pid,
            "rank": rank,
            "type": click_type,
            "time": self.now(),
            "dwell_seconds": None,
        }
        self.fact_clicks[pid] = self.fact_clicks.get(pid, 0) + 1
        return click_id

    def save_dwell_time(self, click_id, seconds):
        """Dwell time sent by the document page when the user leaves it (JavaScript sendBeacon)."""
        if click_id in self.clicks and self.clicks[click_id]["dwell_seconds"] is None:
            self.clicks[click_id]["dwell_seconds"] = round(min(seconds, 1800), 1)  # at most 30 minutes

    def close_open_click(self, session_id):
        """
        Backup for the dwell time: when the user comes back to the results page and the browser did not send it,
        we use the time between the click and this new request.
        """
        for click in reversed(list(self.clicks.values())):
            if click["session_id"] == session_id and click["type"] == "details":
                if click["dwell_seconds"] is None:
                    seconds = (self.now() - click["time"]).total_seconds()
                    click["dwell_seconds"] = round(min(seconds, 1800), 1)
                return

    # ------------------------------------------------------------------ dashboard

    def get_tables(self):
        """The analytics tables as pandas DataFrames."""
        sessions = pd.DataFrame(list(self.sessions.values()))
        requests = pd.DataFrame(self.requests)
        queries = pd.DataFrame(list(self.queries.values()))
        clicks = pd.DataFrame(list(self.clicks.values()))
        missions = pd.DataFrame(list(self.missions.values()))
        return sessions, requests, queries, clicks, missions

    def dashboard_data(self, corpus_titles):
        """
        Compute the key indicators and the data of the charts of the dashboard.

        Argument:
        corpus_titles -- dictionary pid -> title (to show the clicked documents)
        """
        sessions, requests, queries, clicks, missions = self.get_tables()
        data = {"kpi": {}, "charts": {}, "tables": {}}
        kpi = data["kpi"]

        kpi["Visitors"] = int(sessions["visitor_id"].nunique()) if len(sessions) else 0
        kpi["Sessions"] = len(sessions)
        kpi["Requests"] = len(requests)
        kpi["Queries"] = len(queries)
        kpi["Missions"] = len(missions)
        kpi["Clicks"] = len(clicks)
        if len(queries) == 0:
            return data

        clicked_searches = set(clicks["search_id"]) if len(clicks) else set()
        kpi["Click-through rate"] = "{:.0%}".format(queries["search_id"].isin(clicked_searches).mean())
        kpi["Zero-result queries"] = "{:.0%}".format((queries["num_results"] == 0).mean())
        kpi["Queries per session"] = round(len(queries) / max(len(sessions), 1), 2)
        kpi["Mean query length (words)"] = round(float(queries["num_terms"].mean()), 2)
        kpi["Mean search time (ms)"] = round(float(queries["time_ms"].mean()), 1)
        if len(clicks):
            kpi["Mean rank of clicks"] = round(float(clicks["rank"].mean()), 2)
            dwell = clicks["dwell_seconds"].dropna()
            kpi["Median dwell time (s)"] = round(float(dwell.median()), 1) if len(dwell) else "-"

        charts = data["charts"]
        # queries per hour of the day and per day
        hours = queries["time"].dt.hour.value_counts().reindex(range(24), fill_value=0)
        charts["queries_by_hour"] = {"labels": [str(h) for h in range(24)], "values": [int(v) for v in hours]}
        days = queries["time"].dt.date.value_counts().sort_index()
        charts["queries_by_day"] = {"labels": [str(d) for d in days.index], "values": [int(v) for v in days]}

        # most frequent queries and terms
        top_queries = queries["query"].str.lower().str.strip().value_counts().head(10)
        charts["top_queries"] = {"labels": list(top_queries.index), "values": [int(v) for v in top_queries]}
        terms = Counter()
        for query_terms in queries["query_terms"]:
            terms.update(query_terms)
        top_terms = terms.most_common(15)
        charts["top_terms"] = {"labels": [t for t, c in top_terms], "values": [c for t, c in top_terms]}

        # query length
        lengths = queries["num_terms"].value_counts().sort_index()
        charts["query_length"] = {"labels": [str(n) for n in lengths.index], "values": [int(v) for v in lengths]}

        # ranking methods: number of queries and click-through rate
        methods = []
        for method, group in queries.groupby("method"):
            methods.append([method, len(group), round(100 * group["search_id"].isin(clicked_searches).mean(), 1)])
        charts["methods"] = {"labels": [m[0] for m in methods], "queries": [m[1] for m in methods],
                             "ctr": [m[2] for m in methods]}

        # visitor context
        for column in ["browser", "os", "device"]:
            counts = sessions[column].value_counts()
            charts[column] = {"labels": list(counts.index), "values": [int(v) for v in counts]}
        if os.getenv("GEOLOCATION") == "1":
            counts = sessions["country"].value_counts()
            charts["country"] = {"labels": list(counts.index), "values": [int(v) for v in counts]}

        # requests per page
        pages = requests["endpoint"].value_counts() if len(requests) else pd.Series(dtype=int)
        charts["requests_by_page"] = {"labels": [str(p) for p in pages.index], "values": [int(v) for v in pages]}

        if len(clicks):
            # clicks per result position (rank 1 to 20)
            ranks = clicks["rank"].value_counts().reindex(range(1, 21), fill_value=0)
            charts["clicks_by_rank"] = {"labels": [str(r) for r in range(1, 21)], "values": [int(v) for v in ranks]}

            # dwell time in groups
            dwell = clicks["dwell_seconds"].dropna()
            bins = [0, 10, 30, 60, 120, 300, 1801]
            names = ["< 10 s", "10-30 s", "30-60 s", "1-2 min", "2-5 min", "> 5 min"]
            groups = pd.cut(dwell, bins=bins, labels=names, right=False).value_counts().reindex(names, fill_value=0)
            charts["dwell"] = {"labels": names, "values": [int(v) for v in groups]}

            # most clicked documents
            top_docs = clicks.groupby("pid").agg(clicks=("click_id", "count"), mean_rank=("rank", "mean"),
                                                 mean_dwell=("dwell_seconds", "mean"))
            top_docs = top_docs.sort_values("clicks", ascending=False).head(10)
            data["tables"]["top_docs"] = [
                {"pid": pid, "title": corpus_titles.get(pid, pid), "clicks": int(row.clicks),
                 "mean_rank": round(row.mean_rank, 1),
                 "mean_dwell": "-" if pd.isna(row.mean_dwell) else round(row.mean_dwell, 1)}
                for pid, row in top_docs.iterrows()]

        # missions with more than one query
        long_missions = missions[missions["num_queries"] > 1].sort_values("num_queries", ascending=False).head(10)
        data["tables"]["missions"] = []
        for row in long_missions.itertuples():
            mission_queries = queries[queries["mission_id"] == row.mission_id]["query"].tolist()
            data["tables"]["missions"].append({"mission_id": row.mission_id, "num_queries": row.num_queries,
                                               "queries": " → ".join(mission_queries)})
        return data


class ClickedDoc:
    def __init__(self, doc_id, description, counter):
        self.doc_id = doc_id
        self.description = description
        self.counter = counter

    def to_json(self):
        return self.__dict__

    def __str__(self):
        """
        Print the object content as a JSON string
        """
        return json.dumps(self)
