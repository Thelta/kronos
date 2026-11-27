from __future__ import annotations

import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from contextlib import redirect_stderr


PACKAGE_ROOT = Path(__file__).resolve().parents[1] / "packages" / "kronos-train" / "src"
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from kronos_train.cli import build_parser  # noqa: E402
from kronos_train.skill_training_config import SkillDataConfig  # noqa: E402
from kronos_train.training_config import DataConfig, config_from_dict  # noqa: E402
from kronos_train.onnx_export import (  # noqa: E402
    _add_metadata_and_validate,
    _arcface_metadata,
    _normalize_class_names,
    _require_onnx_path,
    _roi_slices,
    export_onnx,
)


class OnnxExportTests(unittest.TestCase):
    def test_existing_checkpoint_data_defaults_inference_batch_to_512(self) -> None:
        config = SkillDataConfig(manifest_path="manifest.jsonl", batch_size=128)

        self.assertEqual(config.batch_size, 128)
        self.assertEqual(config.inference_batch_size, 512)
        self.assertEqual(DataConfig(batch_size=128).inference_batch_size, 512)

    def test_legacy_checkpoint_gallery_manifest_field_is_ignored(self) -> None:
        config = config_from_dict(
            {
                "data": {"manifest_path": "", "canonical_gallery_manifest_path": "gallery.jsonl"},
                "model": {},
                "arcface": {},
                "optimizer": {},
                "losses": {},
                "trainer": {},
            }
        )

        self.assertEqual(config.data.manifest_path, "")
        self.assertFalse(hasattr(config.data, "canonical_gallery_manifest_path"))

    def test_arcface_metadata_includes_configured_batch_size(self) -> None:
        metadata = _arcface_metadata(
            kind="skill",
            config=SimpleNamespace(
                data=SimpleNamespace(
                    image_size=224,
                    batch_size=128,
                    inference_batch_size=512,
                )
            ),
            identities=["Skill_A"],
            output_names=["embedding", "identity_logits", "state_logits", "copy_logits"],
            checkpoint_path=Path("best.pt"),
        )

        self.assertEqual(metadata["batch_size"], 512)
        self.assertEqual(metadata["skill_state_contract_version"], 1)
        self.assertEqual(metadata["native_skill_states"], ["normal", "flash", "dim_gauge", "disabled_gauge", "empty"])

    def test_roi_slices_match_character_crop_rounding(self) -> None:
        y_slice, x_slice = _roi_slices((0.0, 0.68, 0.38, 1.0), 224)

        self.assertEqual((y_slice.start, y_slice.stop), (152, 224))
        self.assertEqual((x_slice.start, x_slice.stop), (0, 86))

    def test_output_requires_onnx_extension(self) -> None:
        with self.assertRaisesRegex(ValueError, "must end in .onnx"):
            _require_onnx_path(Path("model.bin"))

    def test_missing_checkpoint_fails_before_loading_runtime(self) -> None:
        with self.assertRaisesRegex(FileNotFoundError, "Checkpoint not found"):
            export_onnx(
                kind="skill",
                checkpoint_path=Path("missing.pt"),
                output_path=Path("model.onnx"),
            )

    def test_invalid_kind_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unsupported model kind"):
            export_onnx(
                kind="other",  # type: ignore[arg-type]
                checkpoint_path=Path("missing.pt"),
                output_path=Path("model.onnx"),
            )

    def test_checkpoint_kind_mismatch_has_actionable_error(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "best.pt"
            checkpoint_path.touch()
            with patch(
                "kronos_train.onnx_export._detect_arcface_checkpoint_kind",
                return_value="skill",
            ):
                with self.assertRaisesRegex(ValueError, "Use --kind skill"):
                    export_onnx(
                        kind="yolo",
                        checkpoint_path=checkpoint_path,
                        output_path=Path(temp_dir) / "model.onnx",
                    )

    def test_cli_parses_yolo_export_options(self) -> None:
        args = build_parser().parse_args(
            [
                "export-onnx",
                "--kind",
                "yolo",
                "--checkpoint",
                "best.pt",
                "--output",
                "model.onnx",
                "--image-size",
                "1280",
                "--fixed-batch",
            ]
        )

        self.assertEqual(args.kind, "yolo")
        self.assertEqual(args.image_size, 1280)
        self.assertTrue(args.fixed_batch)

    def test_cli_accepts_battle_cost_export_kind(self) -> None:
        args = build_parser().parse_args(
            ["export-onnx", "--kind", "battle_cost", "--checkpoint", "best.pt", "--output", "cost.onnx"]
        )
        self.assertEqual(args.kind, "battle_cost")

    def test_legacy_predict_image_command_is_not_registered(self) -> None:
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            build_parser().parse_args(["predict-image"])

    def test_normalize_class_names_orders_numeric_mapping_keys(self) -> None:
        self.assertEqual(
            _normalize_class_names({1: "skill", 0: "portrait"}),
            ["portrait", "skill"],
        )

    def test_adding_kronos_metadata_preserves_exporter_metadata(self) -> None:
        class MetadataProps(list):
            def add(self):
                entry = SimpleNamespace(key="", value="")
                self.append(entry)
                return entry

        model = SimpleNamespace(
            metadata_props=MetadataProps(
                [SimpleNamespace(key="ultralytics_key", value="preserved")]
            )
        )
        saved = []
        fake_onnx = SimpleNamespace(
            load=lambda path: model,
            save=lambda value, path: saved.append((value, path)),
            checker=SimpleNamespace(check_model=lambda value: None),
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "model.onnx"
            with patch.dict(sys.modules, {"onnx": fake_onnx}):
                _add_metadata_and_validate(
                    output_path,
                    {"model_kind": "yolo", "class_names": ["portrait"]},
                )

        metadata = {entry.key: entry.value for entry in model.metadata_props}
        self.assertEqual(metadata["ultralytics_key"], "preserved")
        self.assertEqual(metadata["model_kind"], "yolo")
        self.assertEqual(metadata["class_names"], '["portrait"]')
        self.assertEqual(len(saved), 1)


if __name__ == "__main__":
    unittest.main()
