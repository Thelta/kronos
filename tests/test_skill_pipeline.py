from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages" / "kronos-shared" / "src"))
sys.path.insert(0, str(ROOT / "packages" / "kronos-train" / "src"))

from kronos_shared import SkillClassificationRow  # noqa: E402
from kronos_train.skill_pipeline import analyze_skill_confusions, build_loaders, evaluate_skill_checkpoint, top_unique_identities, train_skill_from_config  # noqa: E402
from kronos_train.skill_training_config import SkillTrainConfig  # noqa: E402


def make_skill_row(identity: str | None, seed: int, subset: str = "test", *, empty: bool = False) -> SkillClassificationRow:
    return SkillClassificationRow(
        image_path=f"images/{identity or 'empty'}_{seed}.jpg",
        subset=subset,
        mode="classification",
        character_id=None if empty else identity,
        skill_card_id=None if empty else identity,
        assist=False,
        seed=seed,
        background_kind="gradient",
        card_box=[0, 0, 10, 10],
        portrait_box=[0, 0, 8, 8],
        render_mode="full_color_flash" if not empty else "empty",
        obstructions=[],
        quality_policy={"jpeg_quality": 90, "translation_px": [0, 0]},
        empty=empty,
    )


class SkillPipelineTests(unittest.TestCase):
    def test_build_loaders_uses_configured_webdataset_store(self) -> None:
        config = SkillTrainConfig()
        config.data.manifest_path = ""
        config.data.webdataset_shards = ["skills-*.tar"]
        config.data.gallery_count_per_identity = 1
        rows = [
            make_skill_row("Skill_A", 1, subset="train"),
            make_skill_row("Skill_A", 2, subset="train"),
            make_skill_row(None, 3, subset="train", empty=True),
            make_skill_row("Skill_A", 4, subset="val"),
        ]
        image_store = object()

        def dataset_factory(**kwargs):
            return kwargs

        with (
            patch(
                "kronos_train.skill_pipeline.load_webdataset_rows",
                return_value=(rows, image_store, Path("D:/skills")),
            ),
            patch("kronos_train.skill_pipeline.native_label_coverage", return_value={}),
            patch("kronos_train.skill_pipeline.SkillClassificationDataset", side_effect=dataset_factory),
            patch("torch.utils.data.DataLoader", side_effect=lambda dataset, **kwargs: dataset),
        ):
            train_loader, gallery_loader, val_loader, identities, root = build_loaders(config)

        self.assertEqual(identities, ["Skill_A"])
        self.assertEqual(root, Path("D:/skills"))
        self.assertIs(train_loader["image_store"], image_store)
        self.assertIs(gallery_loader["image_store"], image_store)
        self.assertIs(val_loader["image_store"], image_store)

    def test_build_loaders_can_skip_training_gallery_for_canonical_training(self) -> None:
        config = SkillTrainConfig()
        config.data.manifest_path = "D:/fake/skill_cls/manifest.jsonl"
        rows = [
            make_skill_row("Skill_A", 1, subset="train"),
            make_skill_row("Skill_B", 2, subset="train"),
            make_skill_row(None, 3, subset="train", empty=True),
            make_skill_row("Skill_A", 4, subset="val"),
            make_skill_row("Skill_B", 5, subset="val"),
        ]

        def dataset_factory(**kwargs):
            return kwargs["rows"]

        def dataloader_factory(dataset, **kwargs):
            return {"rows": dataset, "batch_size": kwargs["batch_size"]}

        with (
            patch("kronos_train.skill_pipeline.load_rows", return_value=rows),
            patch("kronos_train.skill_pipeline.native_label_coverage", return_value={}),
            patch("kronos_train.skill_pipeline.SkillClassificationDataset", side_effect=dataset_factory),
            patch("torch.utils.data.DataLoader", side_effect=dataloader_factory),
            patch("kronos_train.skill_pipeline.prepare_runtime_subsets", side_effect=AssertionError("training gallery should not be prepared")),
        ):
            train_loader, gallery_loader, val_loader, identities, dataset_root = build_loaders(config, use_training_gallery=False)

        self.assertIsNone(gallery_loader)
        self.assertEqual(identities, ["Skill_A", "Skill_B"])
        self.assertEqual(Path(dataset_root), Path("D:/fake/skill_cls"))
        self.assertEqual(len(train_loader["rows"]), 3)
        self.assertEqual(len(val_loader["rows"]), 2)

    def test_top_unique_identities_collapses_duplicate_gallery_hits(self) -> None:
        import torch

        records = [
            type("Record", (), {"identity_key": "Skill_A"})(),
            type("Record", (), {"identity_key": "Skill_A"})(),
            type("Record", (), {"identity_key": "Skill_B"})(),
            type("Record", (), {"identity_key": "Skill_C"})(),
        ]

        identities = top_unique_identities(torch.tensor([0.9, 0.8, 0.7, 0.6]), records, limit=3)

        self.assertEqual(identities, ["Skill_A", "Skill_B", "Skill_C"])

    def test_evaluate_skill_checkpoint_can_use_canonical_webdataset(self) -> None:
        import torch

        config = SkillTrainConfig()
        config.data.manifest_path = "D:/fake/skill_cls/manifest.jsonl"
        rows = [make_skill_row("Skill_A", 1, subset="test"), make_skill_row(None, 2, subset="test", empty=True)]
        query_loader = object()
        output = io.StringIO()

        canonical_gallery = object()
        with (
                patch("kronos_train.skill_pipeline.load_model_from_checkpoint", return_value=(object(), config, ["Skill_A"], torch.device("cpu"))),
                patch("kronos_train.skill_pipeline.load_training_source", return_value=(rows, object(), Path("D:/skills"))),
                patch("kronos_train.skill_pipeline.prepare_runtime_subsets", side_effect=AssertionError("training gallery should not be prepared")),
                patch("kronos_train.skill_pipeline.native_label_coverage", return_value={}),
            patch("kronos_train.skill_pipeline.SkillClassificationDataset", return_value=object()),
                patch("torch.utils.data.DataLoader", return_value=query_loader),
                patch("kronos_train.skill_pipeline.load_canonical_gallery_webdataset_tensor_store", return_value=canonical_gallery),
                patch(
                    "kronos_train.skill_pipeline.evaluate_retrieval_against_canonical",
                    return_value={"all": {"count": 1, "retrieval_top1": 1.0, "retrieval_top3": 1.0}, "gallery_type": "canonical_image"},
                ) as evaluate_mock,
                redirect_stdout(output),
        ):
            evaluate_skill_checkpoint(Path("checkpoint.pt"), "test_query", "cpu", canonical_shards=["canonical-*.tar"])

        self.assertEqual(json.loads(output.getvalue())["gallery_type"], "canonical_image")
        self.assertIs(evaluate_mock.call_args.kwargs["canonical_gallery"], canonical_gallery)

    def test_analyze_skill_confusions_can_use_canonical_webdataset(self) -> None:
        import torch

        config = SkillTrainConfig()
        config.data.manifest_path = "D:/fake/skill_cls/manifest.jsonl"
        rows = [make_skill_row("Skill_A", 1, subset="test"), make_skill_row(None, 2, subset="test", empty=True)]
        query_loader = object()
        output = io.StringIO()

        canonical_gallery = object()
        with (
                patch("kronos_train.skill_pipeline.load_model_from_checkpoint", return_value=(object(), config, ["Skill_A"], torch.device("cpu"))),
                patch("kronos_train.skill_pipeline.load_training_source", return_value=(rows, object(), Path("D:/skills"))),
                patch("kronos_train.skill_pipeline.prepare_runtime_subsets", side_effect=AssertionError("training gallery should not be prepared")),
                patch("kronos_train.skill_pipeline.native_label_coverage", return_value={}),
            patch("kronos_train.skill_pipeline.SkillClassificationDataset", return_value=object()),
                patch("torch.utils.data.DataLoader", return_value=query_loader),
                patch("kronos_train.skill_pipeline.load_canonical_gallery_webdataset_tensor_store", return_value=canonical_gallery),
                patch(
                    "kronos_train.skill_pipeline.analyze_retrieval_confusions_against_canonical",
                    return_value={"gallery_type": "canonical_image", "sample_count": 1, "overall_closest_competitors": []},
                ) as analyze_mock,
                redirect_stdout(output),
        ):
            analyze_skill_confusions(Path("checkpoint.pt"), "test_query", "cpu", canonical_shards=["canonical-*.tar"])

        self.assertEqual(json.loads(output.getvalue())["gallery_type"], "canonical_image")
        self.assertIs(analyze_mock.call_args.kwargs["canonical_gallery"], canonical_gallery)

    def test_train_skill_can_load_canonical_gallery_from_webdataset(self) -> None:
        config = SkillTrainConfig()
        config.data.manifest_path = "D:/fake/skill_cls/manifest.jsonl"
        config.data.canonical_gallery_webdataset_shards = ["D:/canonical/*.tar"]
        config.trainer.output_dir = tempfile.mkdtemp()
        model = Mock()
        model.to.return_value = model

        with (
            patch(
                "kronos_train.skill_pipeline.build_loaders",
                return_value=(object(), None, object(), ["Skill_A"], Path("D:/fake/skill_cls")),
            ) as build_loaders_mock,
            patch(
                "kronos_train.skill_pipeline.load_canonical_gallery_webdataset_tensor_store",
                return_value=object(),
            ) as canonical_store_mock,
            patch("kronos_train.skill_pipeline.build_skill_model", return_value=model),
            patch("kronos_train.skill_pipeline.build_optimizer", return_value=(Mock(), Mock())),
            patch("kronos_train.skill_pipeline.train_one_epoch", return_value={"loss": 0.1}),
            patch(
                "kronos_train.skill_pipeline.evaluate_retrieval_against_canonical",
                return_value={"all": {"retrieval_top1": 1.0}},
            ),
            patch("kronos_train.skill_pipeline.save_checkpoint"),
        ):
            train_skill_from_config(config, "cpu", dry_run=True)

        self.assertFalse(build_loaders_mock.call_args.kwargs["use_training_gallery"])
        self.assertEqual(canonical_store_mock.call_args.args[0], ["D:/canonical/*.tar"])


if __name__ == "__main__":
    unittest.main()
