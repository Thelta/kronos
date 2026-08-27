from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from kronos_analyzer.student_identity import (
    StudentIdentityResolver,
    student_portrait_url,
)


def payload() -> dict[str, object]:
    return {
        "100": {
            "Id": 100,
            "DevName": "CH0100",
            "PathName": "alice_swimsuit",
            "Name": "Alice (Swimsuit)",
        },
        "101": {
            "Id": 101,
            "DevName": "Alice",
            "PathName": "alice",
            "Name": "Alice",
        },
    }


def english_payload() -> dict[str, object]:
    return {
        "100": {"Id": 100, "Name": "Alice (Swimsuit)"},
        "101": {"Id": 101, "Name": "Alice"},
    }


class StudentIdentityTests(unittest.TestCase):
    def test_resolves_dev_name_and_legacy_path_name_case_insensitively(self) -> None:
        resolver = StudentIdentityResolver.from_payload(
            payload(), en_payload=english_payload(), aliases={}
        )

        by_dev = resolver.resolve("ch0100")
        by_path = resolver.resolve("ALICE_SWIMSUIT")

        self.assertEqual(by_dev.resolved.student_id, "100")
        self.assertEqual(by_dev.method, "dev_name")
        self.assertEqual(by_path.resolved.student_id, "100")
        self.assertEqual(by_path.method, "path_name")
        self.assertEqual(by_path.resolved.display_name_en, "Alice (Swimsuit)")

    def test_explicit_alias_resolves_legacy_model_identity(self) -> None:
        resolver = StudentIdentityResolver.from_payload(
            payload(),
            en_payload=english_payload(),
            aliases={"OldAlice": "CH0100"},
        )

        resolution = resolver.resolve("OldAlice")

        self.assertEqual(resolution.resolved.student_id, "100")
        self.assertEqual(resolution.alias_target, "CH0100")
        self.assertEqual(resolution.method, "alias:dev_name")

    def test_unresolved_identity_is_explicit(self) -> None:
        resolver = StudentIdentityResolver.from_payload(
            payload(), en_payload=english_payload(), aliases={}
        )

        resolution = resolver.resolve("Missing")

        self.assertIsNone(resolution.resolved)
        self.assertEqual(resolution.candidates, ())

    def test_english_catalog_is_required_and_must_cover_japanese_students(self) -> None:
        with self.assertRaisesRegex(TypeError, "en_payload"):
            StudentIdentityResolver.from_payload(payload(), aliases={})

        with self.assertRaisesRegex(ValueError, "missing names for 1 student IDs: 101"):
            StudentIdentityResolver.from_payload(
                payload(),
                en_payload={"100": {"Id": 100, "Name": "Alice (Swimsuit)"}},
                aliases={},
            )

    def test_json_loader_requires_english_catalog_path(self) -> None:
        with TemporaryDirectory() as directory:
            jp_path = Path(directory) / "students.jp.json"
            en_path = Path(directory) / "students.en.json"
            jp_path.write_text(json.dumps(payload()), encoding="utf-8")
            en_path.write_text(json.dumps(english_payload()), encoding="utf-8")

            with self.assertRaisesRegex(TypeError, "en_path"):
                StudentIdentityResolver.from_json(jp_path, aliases={})

            resolver = StudentIdentityResolver.from_json(jp_path, en_path=en_path, aliases={})
            self.assertEqual(resolver.resolve("Alice").resolved.display_name_en, "Alice")

    def test_portrait_url_uses_numeric_student_id(self) -> None:
        self.assertEqual(
            student_portrait_url("100"),
            "https://d10ckrrtuobdz8.cloudfront.net/portraits/100.webp",
        )


if __name__ == "__main__":
    unittest.main()
