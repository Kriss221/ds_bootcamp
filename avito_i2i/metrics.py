"""Binary NDCG and recall, plus strict CSV parsing shared with validation."""

import csv
import math
from pathlib import Path


def read_predictions(path: Path, max_k: int = 100):
    seen_requests = set()
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.reader(file)
        if next(reader, None) != ["request_id", "item_ids"]:
            raise ValueError("Expected exactly the header request_id,item_ids")
        for line, row in enumerate(reader, 2):
            if len(row) != 2 or not row[0] or row[0] in seen_requests:
                raise ValueError(f"Invalid or duplicate request at line {line}")
            seen_requests.add(row[0])
            try:
                items = [int(value) for value in row[1].split()]
            except ValueError as error:
                raise ValueError(f"Non-integer item ID at line {line}") from error
            if len(items) > max_k or len(set(items)) != len(items):
                raise ValueError(f"Too many or duplicate items at line {line}")
            yield row[0], items


def binary_metrics(items, relevant, ndcg_k=10, recall_k=100):
    if not relevant:
        return {f"ndcg@{ndcg_k}": 0.0, f"recall@{recall_k}": 0.0}
    dcg = sum(1 / math.log2(position + 2)
              for position, item in enumerate(items[:ndcg_k]) if item in relevant)
    ideal = sum(1 / math.log2(position + 2) for position in range(min(ndcg_k, len(relevant))))
    return {
        f"ndcg@{ndcg_k}": dcg / ideal,
        f"recall@{recall_k}": len(set(items[:recall_k]) & relevant) / len(relevant),
    }
