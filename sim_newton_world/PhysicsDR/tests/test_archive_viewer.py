from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from sim_newton_world.view_initial_archive import (
    ArchiveRecord,
    load_archive,
    select_records,
    summarize,
)


def _record(composite_id: int, *, passed: bool, penetration: float):
    return ArchiveRecord(
        composite_id=composite_id,
        stage_1_record_id=10 + composite_id,
        stage_2_record_id=20 + composite_id,
        hypothesis={"poses": {}, "com_offsets": {}},
        validation={
            "passed": passed,
            "max_penetration": penetration,
            "contact_persistence": {"a->b": 0.5},
            "failure_reasons": [] if passed else ["penetration"],
        },
    )


class ArchiveViewerTests(unittest.TestCase):
    def test_filters_sorts_and_pages(self):
        records = [
            _record(0, passed=True, penetration=0.001),
            _record(1, passed=False, penetration=0.010),
            _record(2, passed=False, penetration=0.020),
        ]
        selected = select_records(
            records,
            status="failed",
            failure_reasons=["penetration"],
            sort_by="max_penetration",
            descending=True,
            start=0,
            count=1,
        )
        self.assertEqual([record.composite_id for record in selected], [2])

    def test_explicit_ids_preserve_order(self):
        records = [
            _record(0, passed=True, penetration=0.0),
            _record(1, passed=False, penetration=1.0),
        ]
        selected = select_records(
            records,
            status="passed",
            failure_reasons=[],
            sort_by="composite_id",
            descending=False,
            start=0,
            count=1,
            composite_ids=[1, 0],
        )
        self.assertEqual([record.composite_id for record in selected], [1, 0])

    def test_loads_and_joins_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = {
                "composite_id": 7,
                "stage_1_record_id": 11,
                "stage_2_record_id": 12,
                "hypothesis": {"poses": {}, "com_offsets": {}},
            }
            (root / "composite_ledger.jsonl").write_text(
                json.dumps(row) + "\n", encoding="utf-8"
            )
            (root / "physics_validation.json").write_text(
                json.dumps(
                    {
                        "records": {
                            "7": {
                                "passed": True,
                                "failure_reasons": [],
                                "contact_persistence": {},
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            loaded = load_archive(root)
        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded[0].status, "passed")
        self.assertIn("passed=1", summarize(loaded))

    def test_loads_legacy_record_id_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "validated_initial_archive.json").write_text(
                json.dumps(
                    [
                        {
                            "record_id": 17,
                            "hypothesis": {"poses": {}, "com_offsets": {}},
                        }
                    ]
                ),
                encoding="utf-8",
            )
            (root / "physics_validation.json").write_text(
                json.dumps(
                    {
                        "records": {
                            "17": {
                                "passed": True,
                                "failure_reasons": [],
                                "contact_persistence": {},
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            loaded = load_archive(root)
        self.assertEqual(loaded[0].composite_id, 17)
        self.assertEqual(loaded[0].status, "passed")


if __name__ == "__main__":
    unittest.main()
