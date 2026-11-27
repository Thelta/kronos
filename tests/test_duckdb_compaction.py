from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import duckdb

from kronos_analyzer.duckdb_compaction import (
    CompactionVerificationError,
    compact_duckdb,
    compact_in_place,
)


def _write_fragmented(path: Path) -> None:
    with duckdb.connect(str(path)) as connection:
        connection.execute("CREATE TABLE parent (id BIGINT PRIMARY KEY, payload VARCHAR NOT NULL)")
        connection.execute(
            "CREATE TABLE child (id BIGINT NOT NULL REFERENCES parent(id), "
            "embedding FLOAT[4] NOT NULL, note VARCHAR)"
        )
        connection.execute("CREATE VIEW child_notes AS SELECT id, note FROM child")
        for start in range(0, 20_000, 1_000):
            connection.execute(
                "INSERT INTO parent SELECT i, repeat('x', 200) || i FROM range(?, ?) t(i)",
                [start, start + 1_000],
            )
            connection.execute(
                "INSERT INTO child SELECT i, [i, 0.5, NULL::FLOAT, 1]::FLOAT[4], "
                "CASE WHEN i % 3 = 0 THEN NULL ELSE 'n' || i END FROM range(?, ?) t(i)",
                [start, start + 1_000],
            )
            connection.execute("CHECKPOINT")


class DuckDbCompactionTests(unittest.TestCase):
    def test_compaction_shrinks_and_preserves_contents_and_schema(self) -> None:
        with TemporaryDirectory() as directory:
            source = Path(directory) / "source.duckdb"
            _write_fragmented(source)
            before = source.stat().st_size
            with duckdb.connect(str(source), read_only=True) as connection:
                expected = {
                    table: connection.execute(f"SELECT * FROM {table} ORDER BY ALL").fetchall()
                    for table in ("parent", "child", "child_notes")
                }

            before_size, after_size = compact_in_place(source)

            self.assertEqual(before_size, before)
            self.assertLess(after_size, before_size)
            with duckdb.connect(str(source), read_only=True) as connection:
                for table, rows in expected.items():
                    self.assertEqual(
                        connection.execute(f"SELECT * FROM {table} ORDER BY ALL").fetchall(),
                        rows,
                    )
                foreign_keys = connection.execute(
                    "SELECT table_name, referenced_table FROM duckdb_constraints() "
                    "WHERE constraint_type = 'FOREIGN KEY'"
                ).fetchall()
            self.assertEqual(foreign_keys, [("child", "parent")])

    def test_unsupported_schema_objects_are_rejected_and_output_removed(self) -> None:
        with TemporaryDirectory() as directory:
            source = Path(directory) / "source.duckdb"
            output = Path(directory) / "output.duckdb"
            with duckdb.connect(str(source)) as connection:
                connection.execute("CREATE TABLE item (id INTEGER)")
                connection.execute("CREATE INDEX item_id ON item(id)")

            with self.assertRaises(CompactionVerificationError):
                compact_duckdb(source, output)

            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
