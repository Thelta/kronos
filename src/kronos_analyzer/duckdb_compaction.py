"""Rebuild DuckDB files to reclaim space left behind by incremental writes.

DuckDB never shrinks a database file.  Every checkpoint during incremental
appends rewrites partially filled row groups and string overflow blocks and
frees the old copies, so analysis artifacts written in flush batches carry
roughly 40% dead space.  Copying the schema and table contents into a fresh
file reclaims it.  Every table's contents are compared before the copy is
accepted.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any
from uuid import uuid4


class CompactionVerificationError(RuntimeError):
    pass


def compact_duckdb(source: str | Path, destination: str | Path) -> Path:
    """Write a verified, compacted copy of ``source`` to ``destination``."""

    source_path = Path(source).expanduser().resolve()
    output = Path(destination).expanduser().resolve()
    if source_path == output:
        raise ValueError("Compaction source and destination must differ")
    if output.exists():
        raise FileExistsError(f"Compaction destination already exists: {output}")
    import duckdb

    connection = duckdb.connect(str(output))
    try:
        connection.execute(f"ATTACH {_quote_literal(source_path)} AS __compaction_source (READ_ONLY)")
        _reject_unsupported_objects(connection)
        tables = _tables_in_dependency_order(connection)
        connection.execute("BEGIN")
        for _, sql in tables:
            connection.execute(sql)
        for name, _ in tables:
            quoted = _quote_identifier(name)
            connection.execute(
                f"INSERT INTO main.{quoted} SELECT * FROM __compaction_source.main.{quoted}"
            )
        for (sql,) in connection.execute(
            """
            SELECT sql FROM duckdb_views()
            WHERE database_name = '__compaction_source' AND NOT internal
            ORDER BY view_oid
            """
        ).fetchall():
            connection.execute(sql)
        connection.execute("COMMIT")
        _verify_copy(connection, [name for name, _ in tables])
        connection.execute("DETACH __compaction_source")
        connection.execute("CHECKPOINT")
    except BaseException:
        connection.close()
        output.unlink(missing_ok=True)
        raise
    connection.close()
    return output


def compact_in_place(path: str | Path) -> tuple[int, int]:
    """Replace ``path`` with a verified compacted copy; return old/new sizes."""

    target = Path(path).expanduser().resolve()
    staging = target.parent / f".{target.name}.compact.{uuid4().hex}.tmp"
    before = target.stat().st_size
    try:
        compact_duckdb(target, staging)
        after = staging.stat().st_size
        os.replace(staging, target)
    finally:
        staging.unlink(missing_ok=True)
    return before, after


def _reject_unsupported_objects(connection: Any) -> None:
    # Only tables and views are copied.  Refuse rather than silently drop
    # anything else a future schema might add.
    checks = {
        "indexes": "SELECT count(*) FROM duckdb_indexes() WHERE database_name = '__compaction_source'",
        "sequences": "SELECT count(*) FROM duckdb_sequences() WHERE database_name = '__compaction_source'",
        "macros": "SELECT count(*) FROM duckdb_functions() WHERE database_name = '__compaction_source' AND NOT internal",
        "types": "SELECT count(*) FROM duckdb_types() WHERE database_name = '__compaction_source' AND NOT internal",
        "comments": "SELECT count(*) FROM duckdb_tables() WHERE database_name = '__compaction_source' AND comment IS NOT NULL",
        "schemas": "SELECT count(*) FROM duckdb_schemas() WHERE database_name = '__compaction_source' AND NOT internal AND schema_name <> 'main'",
    }
    found = {
        kind: count
        for kind, query in checks.items()
        if (count := int(connection.execute(query).fetchone()[0]))
    }
    if found:
        raise CompactionVerificationError(
            f"Compaction does not support these schema objects: {found}"
        )


def _tables_in_dependency_order(connection: Any) -> list[tuple[str, str]]:
    tables = {
        name: sql
        for name, sql in connection.execute(
            """
            SELECT table_name, sql FROM duckdb_tables()
            WHERE database_name = '__compaction_source' AND schema_name = 'main'
            ORDER BY table_oid
            """
        ).fetchall()
    }
    dependencies: dict[str, set[str]] = {name: set() for name in tables}
    for table, referenced in connection.execute(
        """
        SELECT table_name, referenced_table FROM duckdb_constraints()
        WHERE database_name = '__compaction_source' AND constraint_type = 'FOREIGN KEY'
        """
    ).fetchall():
        if referenced != table:
            dependencies[table].add(referenced)
    ordered: list[tuple[str, str]] = []
    placed: set[str] = set()
    while len(ordered) < len(tables):
        ready = [
            name
            for name in tables
            if name not in placed and dependencies[name] <= placed
        ]
        if not ready:
            raise CompactionVerificationError("Foreign keys form a cycle")
        for name in ready:
            ordered.append((name, tables[name]))
            placed.add(name)
    return ordered


def _verify_copy(connection: Any, tables: list[str]) -> None:
    for name in tables:
        quoted = _quote_identifier(name)
        source_columns = connection.execute(
            f"SELECT column_name, data_type FROM duckdb_columns() "
            f"WHERE database_name = '__compaction_source' AND table_name = ? ORDER BY column_index",
            [name],
        ).fetchall()
        copied_columns = connection.execute(
            f"SELECT column_name, data_type FROM duckdb_columns() "
            f"WHERE database_name = current_database() AND table_name = ? ORDER BY column_index",
            [name],
        ).fetchall()
        if source_columns != copied_columns:
            raise CompactionVerificationError(f"Column mismatch in {name}")
        source_count, copied_count, missing, extra = connection.execute(
            f"""
            SELECT
                (SELECT count(*) FROM __compaction_source.main.{quoted}),
                (SELECT count(*) FROM main.{quoted}),
                (SELECT count(*) FROM (
                    SELECT * FROM __compaction_source.main.{quoted} EXCEPT ALL SELECT * FROM main.{quoted}
                )),
                (SELECT count(*) FROM (
                    SELECT * FROM main.{quoted} EXCEPT ALL SELECT * FROM __compaction_source.main.{quoted}
                ))
            """
        ).fetchone()
        if source_count != copied_count or missing or extra:
            raise CompactionVerificationError(
                f"Content mismatch in {name}: rows {source_count} -> {copied_count}, "
                f"missing={missing}, extra={extra}"
            )


def _quote_identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def _quote_literal(value: Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


__all__ = ["CompactionVerificationError", "compact_duckdb", "compact_in_place"]
