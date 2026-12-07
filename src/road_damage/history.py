"""Local SQLite history storage."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def init_db(path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE IF NOT EXISTS analyses (id INTEGER PRIMARY KEY AUTOINCREMENT, inspection_id TEXT UNIQUE, filename TEXT NOT NULL, created_at TEXT NOT NULL, road_name TEXT DEFAULT '', location TEXT DEFAULT '', notes TEXT DEFAULT '', summary_json TEXT NOT NULL)")
        columns = {row[1] for row in connection.execute("PRAGMA table_info(analyses)")}
        for name, definition in [("inspection_id", "TEXT"), ("road_name", "TEXT DEFAULT ''"), ("location", "TEXT DEFAULT ''"), ("notes", "TEXT DEFAULT ''")]:
            if name not in columns:
                connection.execute(f"ALTER TABLE analyses ADD COLUMN {name} {definition}")
        connection.execute("CREATE TABLE IF NOT EXISTS maintenance (id INTEGER PRIMARY KEY AUTOINCREMENT, inspection_id TEXT NOT NULL, status TEXT NOT NULL, notes TEXT DEFAULT '', repair_date TEXT DEFAULT '', created_at TEXT NOT NULL)")


def save_analysis(path: str | Path, filename: str, created_at: str, summary: dict[str, Any], road_name: str = "", location: str = "", notes: str = "") -> str:
    init_db(path)
    inspection_id = f"INS-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:8].upper()}"
    with sqlite3.connect(path) as connection:
        connection.execute("INSERT INTO analyses(inspection_id, filename, created_at, road_name, location, notes, summary_json) VALUES (?, ?, ?, ?, ?, ?, ?)", (inspection_id, filename, created_at, road_name, location, notes, json.dumps(summary)))
    return inspection_id


def list_analyses(path: str | Path, limit: int = 100) -> list[dict[str, Any]]:
    init_db(path)
    with sqlite3.connect(path) as connection:
        rows = connection.execute("SELECT id, inspection_id, filename, created_at, road_name, location, notes, summary_json FROM analyses ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [{"id": row[0], "inspection_id": row[1] or f"LEGACY-{row[0]}", "filename": row[2], "created_at": row[3], "road_name": row[4] or "", "location": row[5] or "", "notes": row[6] or "", **json.loads(row[7])} for row in rows]


def delete_analysis(path: str | Path, analysis_id: int) -> None:
    init_db(path)
    with sqlite3.connect(path) as connection:
        connection.execute("DELETE FROM analyses WHERE id = ?", (analysis_id,))


def save_maintenance(path: str | Path, inspection_id: str, status: str, notes: str = "", repair_date: str = "") -> None:
    allowed = {"Reported", "Under Review", "In Progress", "Completed"}
    if status not in allowed:
        raise ValueError(f"status must be one of {sorted(allowed)}")
    init_db(path)
    with sqlite3.connect(path) as connection:
        connection.execute("INSERT INTO maintenance(inspection_id, status, notes, repair_date, created_at) VALUES (?, ?, ?, ?, ?)", (inspection_id, status, notes, repair_date, datetime.now(timezone.utc).isoformat()))


def list_maintenance(path: str | Path, inspection_id: str | None = None) -> list[dict[str, Any]]:
    init_db(path)
    query = "SELECT id, inspection_id, status, notes, repair_date, created_at FROM maintenance"
    params: tuple[Any, ...] = ()
    if inspection_id:
        query += " WHERE inspection_id = ?"
        params = (inspection_id,)
    query += " ORDER BY id DESC"
    with sqlite3.connect(path) as connection:
        rows = connection.execute(query, params).fetchall()
    return [{"id": row[0], "inspection_id": row[1], "status": row[2], "notes": row[3], "repair_date": row[4], "created_at": row[5]} for row in rows]

