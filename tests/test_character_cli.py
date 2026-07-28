from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from kronos_analyzer.character_prediction import CharacterCardPrediction
from kronos_analyzer.cli import build_parser


class CharacterCliTests(unittest.TestCase):
    def test_parser_registers_runtime_command_and_not_legacy_training_command(self) -> None:
        args = build_parser().parse_args(
            [
                "predict-character-image",
                "--model",
                "character.onnx",
                "--cache",
                "portrait_embeddings.duckdb",
                "--image",
                "crop.png",
                "--provider",
                "cpu",
            ]
        )

        self.assertEqual(args.command, "predict-character-image")
        self.assertEqual(args.provider, "cpu")

    def test_command_writes_non_empty_payload_and_dump(self) -> None:
        probabilities = np.zeros(10, dtype=np.float32)
        probabilities[7] = 1.0
        predictor = SimpleNamespace(
            predict=lambda image: CharacterCardPrediction(
                embedding=np.asarray([1.0, 0.0], dtype=np.float32),
                empty_probability=0.1,
                star_state_probabilities=probabilities,
                assist_probability=0.8,
            )
        )
        recognition = SimpleNamespace(
            character_id="Airi",
            top_matches=(
                SimpleNamespace(character_id="Airi", similarity=0.97),
                SimpleNamespace(character_id="Aris", similarity=0.82),
            ),
        )
        recognizer = SimpleNamespace(recognize_embedding=lambda embedding: recognition)
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = root / "crop.png"
            self.assertTrue(cv2.imwrite(str(image_path), np.full((4, 6, 3), 128, dtype=np.uint8)))
            dump_dir = root / "dump"
            args = build_parser().parse_args(
                [
                    "predict-character-image",
                    "--model",
                    "character.onnx",
                    "--cache",
                    "portrait_embeddings.duckdb",
                    "--image",
                    str(image_path),
                    "--provider",
                    "cpu",
                    "--pad-ratio",
                    "0.5",
                    "--dump-dir",
                    str(dump_dir),
                ]
            )
            output = io.StringIO()
            with (
                patch("kronos_analyzer.inference_layers.CharacterArcFaceLayer", return_value=object()),
                patch("kronos_analyzer.character_prediction.CharacterCardPredictor", return_value=predictor),
                patch("kronos_analyzer.character_recognition.CharacterRecognizer.from_cache", return_value=recognizer),
                redirect_stdout(output),
            ):
                self.assertEqual(args.handler(args), 0)

            payload = json.loads(output.getvalue())
            self.assertEqual(payload["predicted_character_id"], "Airi")
            self.assertEqual(payload["predicted_star_state"], "blue_3")
            self.assertTrue(payload["predicted_assist"])
            self.assertEqual([match["character_id"] for match in payload["top_matches"]], ["Airi", "Aris"])
            self.assertTrue((dump_dir / "full.png").is_file())
            self.assertEqual(json.loads((dump_dir / "result.json").read_text(encoding="utf-8")), payload)

    def test_command_empty_gate_omits_recognition(self) -> None:
        predictor = SimpleNamespace(
            predict=lambda image: CharacterCardPrediction(
                embedding=np.asarray([1.0, 0.0], dtype=np.float32),
                empty_probability=0.9,
                star_state_probabilities=np.full(10, 0.1, dtype=np.float32),
                assist_probability=0.8,
            )
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            image_path = Path(temp_dir) / "crop.png"
            self.assertTrue(cv2.imwrite(str(image_path), np.zeros((4, 4, 3), dtype=np.uint8)))
            args = build_parser().parse_args(
                ["predict-character-image", "--model", "character.onnx", "--cache", "cache.duckdb", "--image", str(image_path)]
            )
            output = io.StringIO()
            with (
                patch("kronos_analyzer.inference_layers.CharacterArcFaceLayer", return_value=object()),
                patch("kronos_analyzer.character_prediction.CharacterCardPredictor", return_value=predictor),
                patch("kronos_analyzer.character_recognition.CharacterRecognizer.from_cache", side_effect=AssertionError("cache must not be opened")),
                redirect_stdout(output),
            ):
                self.assertEqual(args.handler(args), 0)

        payload = json.loads(output.getvalue())
        self.assertEqual(payload["predicted_character_id"], "empty")
        self.assertEqual(payload["top_matches"], [])


if __name__ == "__main__":
    unittest.main()
