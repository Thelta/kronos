from __future__ import annotations

import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages" / "kronos-train" / "src"))

from kronos_train.training_config import apply_overrides  # noqa: E402


class TrainingConfigTests(unittest.TestCase):
    def test_apply_overrides_parses_json_array(self) -> None:
        payload = {"data": {"webdataset_shards": []}}

        updated = apply_overrides(
            payload,
            ['data.webdataset_shards=["D:/training/classification-*.tar"]'],
        )

        self.assertEqual(
            updated["data"]["webdataset_shards"],
            ["D:/training/classification-*.tar"],
        )

    def test_apply_overrides_parses_powershell_array_with_stripped_quotes(self) -> None:
        payload = {"data": {"webdataset_shards": []}}

        updated = apply_overrides(
            payload,
            ["data.webdataset_shards=[D:/training/classification-*.tar]"],
        )

        self.assertEqual(
            updated["data"]["webdataset_shards"],
            ["D:/training/classification-*.tar"],
        )


if __name__ == "__main__":
    unittest.main()
