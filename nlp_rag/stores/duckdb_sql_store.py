"""Deterministic SQL query execution and F1 analytics helpers over data/gold/*.parquet."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional
import duckdb


class DuckDBGoldSQLStore:
    def __init__(self, gold_dir: Path) -> None:
        self.gold_dir = Path(gold_dir)

    def _register_views(self, con: duckdb.DuckDBPyConnection) -> List[str]:
        tables = [
            "dim_constructors",
            "dim_drivers",
            "dim_races",
            "fact_session_results",
            "ref_nationality_region",
        ]
        registered: List[str] = []
        for tbl in tables:
            parquet_path = self.gold_dir / tbl
            if parquet_path.exists():
                glob_pattern = str(parquet_path / "**" / "*.parquet").replace("'", "''")
                con.execute(f"CREATE OR REPLACE VIEW {tbl} AS SELECT * FROM read_parquet('{glob_pattern}')")
                registered.append(tbl)
        return registered

    def get_table_columns(self, table_name: str) -> List[str]:
        with duckdb.connect(database=":memory:") as con:
            self._register_views(con)
            rows = con.execute(f"DESCRIBE {table_name}").fetchall()
            return [str(r[0]) for r in rows]

    def query_sql(self, sql: str, params: List[Any] | None = None) -> List[Dict[str, Any]]:
        with duckdb.connect(database=":memory:") as con:
            self._register_views(con)
            rel = con.execute(sql, params or [])
            cols = [desc[0] for desc in rel.description]
            return [dict(zip(cols, row)) for row in rel.fetchall()]

    def position_gain_summary(
        self,
        limit: int = 10,
        season: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        cols = set(self.get_table_columns("fact_session_results"))
        if {"grid_position", "final_position"}.issubset(cols):
            gain_expr = "(CAST(grid_position AS DOUBLE) - CAST(final_position AS DOUBLE))"
            grid_col, pos_col = "grid_position", "final_position"
        elif {"grid", "positionOrder"}.issubset(cols):
            gain_expr = "(CAST(grid AS DOUBLE) - CAST(positionOrder AS DOUBLE))"
            grid_col, pos_col = "grid", "positionOrder"
        else:
            return self.query_sql(f"SELECT * FROM fact_session_results LIMIT {int(limit)}")

        group_col = (
            "driver_id"
            if "driver_id" in cols
            else ("driverId" if "driverId" in cols else None)
        )
        where_clauses = [f"{grid_col} IS NOT NULL", f"{pos_col} IS NOT NULL"]
        params: List[Any] = []
        if season is not None and "season" in cols:
            where_clauses.append("season = ?")
            params.append(int(season))
        where_sql = " AND ".join(where_clauses)

        if group_col:
            sql = f"""
                SELECT
                    {group_col} AS driver_key,
                    COUNT(*) AS starts,
                    ROUND(AVG({gain_expr}), 3) AS avg_position_gain,
                    ROUND(
                        SUM(CASE WHEN {gain_expr} > 0 THEN 1 ELSE 0 END) * 100.0
                        / NULLIF(COUNT(*), 0),
                        2
                    ) AS pct_gained_positions
                FROM fact_session_results
                WHERE {where_sql}
                GROUP BY {group_col}
                HAVING COUNT(*) >= 5
                ORDER BY avg_position_gain DESC
                LIMIT ?
            """
            params.append(int(limit))
            return self.query_sql(sql, params)

        sql = f"""
            SELECT
                ROUND(AVG({gain_expr}), 3) AS avg_position_gain,
                COUNT(*) AS valid_rows
            FROM fact_session_results
            WHERE {where_sql}
        """
        return self.query_sql(sql, params)

    def to_evidence_candidates(self, rows: List[Dict[str, Any]], label: str = "gold_sql") -> List[Dict[str, Any]]:
        candidates: List[Dict[str, Any]] = []
        for idx, row in enumerate(rows[:15]):
            summary = ", ".join(f"{k}={v}" for k, v in row.items())
            candidates.append({
                "id": f"sql_{label}_{idx}",
                "source": "duckdb_sql",
                "text": f"[Gold SQL | {label}] {summary}",
                "metadata": row,
            })
        return candidates