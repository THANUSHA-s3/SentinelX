"""SQLite persistence for scan history and dashboard statistics."""
import os
import sqlite3
import time

DB_PATH = os.environ.get(
    "SENTINELX_DB", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "scans.db"))


def connect():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    con.execute(
        """CREATE TABLE IF NOT EXISTS scans(
             id INTEGER PRIMARY KEY AUTOINCREMENT,
             ts REAL, kind TEXT, input TEXT, score REAL, verdict TEXT)""")
    return con


def log_scan(kind, text, score, verdict):
    with connect() as con:
        con.execute("INSERT INTO scans(ts,kind,input,score,verdict) VALUES (?,?,?,?,?)",
                    (time.time(), kind, text[:500], score, verdict))


def history(limit=15):
    with connect() as con:
        rows = con.execute("SELECT * FROM scans ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]


def stats():
    with connect() as con:
        total = con.execute("SELECT COUNT(*) c FROM scans").fetchone()["c"]
        by = {r["verdict"]: r["c"] for r in con.execute(
            "SELECT verdict, COUNT(*) c FROM scans GROUP BY verdict")}
    return {"total": total, "safe": by.get("safe", 0),
            "suspicious": by.get("suspicious", 0), "phishing": by.get("phishing", 0)}
