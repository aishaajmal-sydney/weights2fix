"""SQLite registry of every run in a trial."""
from __future__ import annotations

import json
import sqlite3
import time


class Registry:
    def __init__(self, path: str):
        self.db = sqlite3.connect(path)
        self.db.execute("""CREATE TABLE IF NOT EXISTS runs (
            run_id TEXT PRIMARY KEY, agent TEXT, rationale TEXT, started REAL, finished REAL,
            status TEXT, gpu_seconds REAL, val_score REAL, config TEXT, metrics TEXT, error TEXT)""")
        cols = [c[1] for c in self.db.execute("PRAGMA table_info(runs)")]
        if "extra" not in cols:   # evidence record (author, proposal, parent, code version, ...); added for v3
            self.db.execute("ALTER TABLE runs ADD COLUMN extra TEXT")
        self.db.commit()

    def new_id(self) -> str:
        n = self.db.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
        return f"run_{n + 1:03d}"

    def add(self, **row):
        row.setdefault("finished", time.time())
        for k in ("config", "metrics", "extra"):
            if k in row and not isinstance(row[k], str):
                row[k] = json.dumps(row[k])
        cols = ",".join(row)
        self.db.execute(f"INSERT INTO runs ({cols}) VALUES ({','.join('?' * len(row))})", list(row.values()))
        self.db.commit()

    def get(self, run_id: str) -> dict | None:
        cur = self.db.execute("SELECT * FROM runs WHERE run_id=?", (run_id,))
        r = cur.fetchone()
        if not r:
            return None
        d = dict(zip([c[0] for c in cur.description], r))
        for k in ("config", "metrics", "extra"):
            d[k] = json.loads(d[k]) if d.get(k) else None
        return d

    def all(self, order: str = "finished") -> list[dict]:
        ids = [r[0] for r in self.db.execute(f"SELECT run_id FROM runs ORDER BY {order}")]
        return [self.get(i) for i in ids]

    def best(self) -> dict | None:
        r = self.db.execute("SELECT run_id FROM runs WHERE status='ok' "
                            "ORDER BY val_score DESC LIMIT 1").fetchone()
        return self.get(r[0]) if r else None
