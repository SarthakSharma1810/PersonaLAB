"""SQLite helpers for the Virtual User Simulation Platform."""

import json
import sqlite3
from pathlib import Path
from typing import Any


DB_PATH = Path(__file__).resolve().parent / "persona.db"


def get_connection() -> sqlite3.Connection:
    """Create and return a connection to the project's SQLite database."""
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database() -> None:
    """Create the experiments table if it does not already exist."""
    with get_connection() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS experiments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                product_name TEXT NOT NULL,
                product_description TEXT NOT NULL,
                features_json TEXT NOT NULL,
                persona_count INTEGER NOT NULL,
                results_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        connection.commit()


def save_experiment(
    product_name: str,
    product_description: str,
    features: list[str],
    results: list[dict[str, Any]],
    created_at: str,
) -> int:
    """Save one completed simulation and return its database ID."""
    with get_connection() as connection:
        cursor = connection.execute(
            """
            INSERT INTO experiments (
                product_name,
                product_description,
                features_json,
                persona_count,
                results_json,
                created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                product_name,
                product_description,
                json.dumps(features, ensure_ascii=False),
                len(results),
                json.dumps(results, ensure_ascii=False),
                created_at,
            ),
        )
        connection.commit()
        return int(cursor.lastrowid)


def get_all_experiments() -> list[dict[str, Any]]:
    """Return saved experiments, newest first."""
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT id, product_name, product_description, features_json,
                   persona_count, results_json, created_at
            FROM experiments
            ORDER BY id DESC
            """
        ).fetchall()

    experiments = []
    for row in rows:
        item = dict(row)
        item["features"] = json.loads(item.pop("features_json"))
        item["results"] = json.loads(item.pop("results_json"))
        experiments.append(item)
    return experiments


def get_experiment(experiment_id: int) -> dict[str, Any] | None:
    """Return one saved experiment by ID, or None if it does not exist."""
    with get_connection() as connection:
        row = connection.execute(
            """
            SELECT id, product_name, product_description, features_json,
                   persona_count, results_json, created_at
            FROM experiments
            WHERE id = ?
            """,
            (experiment_id,),
        ).fetchone()

    if row is None:
        return None

    item = dict(row)
    item["features"] = json.loads(item.pop("features_json"))
    item["results"] = json.loads(item.pop("results_json"))
    return item
