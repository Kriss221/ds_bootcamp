"""A broad candidate tail must preserve the precise prefix and request coverage."""

import unittest
import duckdb
from avito_i2i.hybrid import fuse_with_pool


class CandidatePoolTest(unittest.TestCase):
    def test_prefix_deduplication_sparse_fallback_and_empty_primary(self):
        with duckdb.connect(config={"memory_limit": "128MB", "threads": 1}) as con:
            for name in ("personal", "popular"):
                con.execute(f"CREATE TABLE {name}_source(request_id VARCHAR, item_id INTEGER, position INTEGER)")
            primary = {"q1": [3, 1, 2, 4, 5, 6], "q2": [10, 11, 12, 13, 14]}
            retrieval = {"q1": [9, 3, 7, 1, 8, 2], "q2": [99], "q3": [20, 21, 22]}
            for source, values in (("personal", primary), ("popular", retrieval)):
                con.executemany(f"INSERT INTO {source}_source VALUES (?, ?, ?)",
                                [(request, item, position) for request, items in values.items()
                                 for position, item in enumerate(items, 1)])
            fuse_with_pool(con, {"personal": 1}, {"popular": 1}, k=5, protected_top_k=2)
            actual = {}
            for request, item, position in con.execute("SELECT request_id, item_id, position FROM ranked ORDER BY request_id, position").fetchall():
                actual.setdefault(request, []).append(item)
            self.assertEqual(actual, {"q1": [3, 1, 9, 7, 8], "q2": [10, 11, 99, 12, 13], "q3": [20, 21, 22]})
            fuse_with_pool(con, {"personal": 1}, {"popular": 1}, k=2, protected_top_k=2)
            self.assertEqual(con.execute("SELECT item_id FROM ranked WHERE request_id='q1' ORDER BY position").fetchall(), [(3,), (1,)])


if __name__ == "__main__":
    unittest.main()
