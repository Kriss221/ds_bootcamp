"""Shared DuckDB settings and small I/O helpers."""

import json
import logging
from pathlib import Path
from time import perf_counter
from contextlib import contextmanager

import duckdb

DAY_US = 86_400_000_000
LOGGER = logging.getLogger("avito_i2i")


def sql_path(path: Path | str) -> str:
    """Quote a path as a SQL string, including paths containing apostrophes."""
    return "'" + str(Path(path).resolve()).replace("'", "''") + "'"


def connect(work_dir: Path, memory_limit: str = "1GB", threads: int = 2):
    work_dir.mkdir(parents=True, exist_ok=True)
    spill = work_dir / "spill"
    spill.mkdir(exist_ok=True)
    return duckdb.connect(config={
        "memory_limit": memory_limit,
        "threads": threads,
        "temp_directory": str(spill.resolve()),
        "max_temp_directory_size": "20GB",
        "preserve_insertion_order": False,
    })


def configure_logging():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")


@contextmanager
def timed(label: str):
    start = perf_counter()
    LOGGER.info("%s: start", label)
    try:
        yield
    finally:
        LOGGER.info("%s: %.2f sec", label, perf_counter() - start)


def query_records(connection, sql: str, parameters=None):
    cursor = connection.execute(sql, parameters or [])
    columns = [column[0] for column in cursor.description]
    return [dict(zip(columns, row)) for row in cursor.fetchall()]


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def add_resource_arguments(parser):
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--memory-limit", default="1GB")
    parser.add_argument("--threads", type=int, default=2)
