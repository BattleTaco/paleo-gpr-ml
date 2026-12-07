"""Counting rule for the GBIF derived dataset, no network."""
from src.data.gbif_derived_dataset import count_datasets, record_row


def test_counts_skip_gone_and_duplicates():
    rows = [
        record_row("1", "gbif_pilot", {"datasetKey": "A", "license": "CC0"}),
        record_row("2", "gbif_pilot", {"datasetKey": "A"}),
        record_row("2", "gbif_genus", {"datasetKey": "A"}),  # same record in both manifests
        record_row("3", "gbif_genus", {"datasetKey": "B"}),
        record_row("4", "gbif_genus", None),
    ]
    assert rows[-1]["status"] == "gone"
    assert count_datasets(rows) == {"A": 2, "B": 1}
